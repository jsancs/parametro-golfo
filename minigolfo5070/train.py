#!/usr/bin/env python3
"""Entrena Minigolfo en una sola GPU y exporta los cinco cortes en formato HF."""

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import transformers
from filelock import FileLock, Timeout
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from baseline.model import GPT
from baseline.train import CHECKPOINTS, CTX, DATASET, REVISION, VOCAB, save_hf as save_baseline_hf
from minigolfo5070.modeling_qwen3_copy import Qwen3CopyForCausalLM
from minigolfo5070.optim import Muon, build_optimizers, lr_scale, warmup_steps


PARQUET = "data/train-00000-of-00004.parquet"
DATA_SHA = "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
ROWS, BATCH, BUDGET = 500_000, 100, 300_000_000_000_000_000
HOLDOUT_START, HOLDOUT_ROWS = 4096, 32
FLOPS_METHOD = (
    "6ND + 12 × D × capas × ancho × contexto para QK y AV con matrices completas "
    "+ 10 × a² × (2b + a) por matriz de Muon de lados a ≤ b y actualización"
)
FULL = dict(hidden_size=640, intermediate_size=1792, num_hidden_layers=15,
            num_attention_heads=10, num_key_value_heads=2, head_dim=64)
SMALL = dict(hidden_size=192, intermediate_size=512, num_hidden_layers=4,
             num_attention_heads=6, num_key_value_heads=2, head_dim=32)
CONTROL = dict(layers=4, width=192, heads=6, mlp=768)
COPY_DIM = 64
ECO_VARIANTS = ("eco", "eco-base")
COPY_VARIANTS = ("copia", "sufijo", *ECO_VARIANTS)
ECO_BATCH = 25


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perfil", choices=("final", "qwen-local", "gpt-local"), default="final")
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--dispositivo", choices=("cuda", "cpu", "directml"), default="cuda")
    parser.add_argument("--hilos", type=int, default=6)
    parser.add_argument("--microbatch", type=int, default=5)
    parser.add_argument("--datos", type=Path, help="ruta al primer parquet oficial")
    parser.add_argument("--salida", type=Path)
    parser.add_argument("--pasos", type=int, help="ejecución corta, con calendario propio")
    parser.add_argument("--hasta", type=int, help="pausa en este paso conservando el calendario")
    parser.add_argument("--adamw-local", action="store_true", help="ablación de Muon para qwen-local")
    parser.add_argument("--variante", choices=("muon", "normuon", *COPY_VARIANTS), default="muon")
    parser.add_argument("--pares", action="store_true", help="memoria de bigramas para sufijo, eco o eco-base")
    parser.add_argument("--ema", action="store_true", help="exporta la media móvil en lugar de los pesos del paso")
    parser.add_argument("--presupuesto", action="store_true", help="muestra el plan sin datos ni GPU")
    parser.add_argument("--compile", action="store_true", help="compila el forward de CUDA (opcional)")
    args = parser.parse_args()
    final = args.perfil == "final"
    args.lote = BATCH if final else 8
    if args.variante in ECO_VARIANTS:
        args.lote = ECO_BATCH if final else 4
    args.total = args.pasos if args.pasos is not None else (ROWS // args.lote if final else 64)
    args.receta = "baseline" if args.perfil == "gpt-local" else args.variante
    if args.perfil == "gpt-local" and args.variante != "muon":
        parser.error("--variante requiere un perfil Qwen3")
    if args.pares and args.variante not in ("sufijo", *ECO_VARIANTS):
        parser.error("--pares requiere --variante sufijo, eco o eco-base")
    if args.ema and args.variante not in ECO_VARIANTS:
        parser.error("--ema requiere --variante eco o eco-base")
    if args.adamw_local:
        if args.perfil != "qwen-local" or args.variante != "muon":
            parser.error("--adamw-local requiere --perfil qwen-local sin otra variante")
        args.receta = "adamw"
    max_steps = (ROWS if final else HOLDOUT_START) // args.lote
    if not 1 <= args.total <= max_steps:
        parser.error(f"--pasos debe estar entre 1 y {max_steps}")
    if args.hasta is not None and not 1 <= args.hasta <= args.total:
        parser.error("--hasta debe estar entre 1 y el número total de pasos")
    if args.microbatch <= 0 or args.hilos <= 0:
        parser.error("--microbatch y --hilos deben ser positivos")
    if args.compile and args.dispositivo != "cuda":
        parser.error("--compile requiere CUDA")
    if final and args.dispositivo != "cuda" and args.pasos is None and not args.presupuesto:
        parser.error("la ejecución oficial requiere CUDA BF16, usa --pasos para una prueba local")
    if args.salida is None:
        name = f"{args.perfil}-{args.receta}-s{args.semilla}"
        if args.pares:
            name += "-pares"
        if args.ema:
            name += "-ema"
        if args.pasos is not None:
            name += f"-p{args.pasos}"
        args.salida = ROOT / "resultados" / "minigolfo5070" / name
    return args


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rows(path, count):
    """Lee un prefijo sin mezclar filas ni cruzar los límites de contexto."""
    for file, expected in ((path, DATA_SHA), (TOKENIZER, TOKENIZER_SHA)):
        if sha256(file) != expected:
            raise ValueError(f"SHA-256 inesperado en {file}")
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != ROWS:
        raise ValueError(f"Se esperaban {ROWS} filas en {path}")
    result = np.empty((count, CTX + 1), dtype=np.uint16)
    offset = 0
    for batch in parquet.iter_batches(batch_size=8192, columns=["tokens"]):
        used = min(batch.num_rows, count - offset)
        column = batch.column(0).slice(0, used)
        tokens = column.flatten().to_numpy().reshape(used, CTX + 1)
        result[offset:offset + used] = tokens
        offset += used
        if offset == count:
            break
    if offset != count:
        raise ValueError(f"Solo se pudieron leer {offset} filas de {count}")
    return result


def model_spec(profile, variant, pairs=False):
    spec = dict(FULL if profile == "final" else SMALL)
    if variant in COPY_VARIANTS:
        spec["copy_head_dim"] = COPY_DIM
    if variant in ("sufijo", "eco"):
        spec["suffix_copy"] = True
    if pairs:
        if profile == "final":
            spec.update(pair_dim=32, pair_sizes=[65521, 65519])
        else:
            spec.update(pair_dim=16, pair_sizes=[32749, 32719])
    if profile == "final" and variant in ECO_VARIANTS:
        spec["intermediate_size"] = 1536
    elif profile == "final" and pairs:
        spec["intermediate_size"] = 1664
    return spec


def make_model(profile, variant="muon", pairs=False):
    if profile == "gpt-local":
        return GPT(VOCAB, **CONTROL, context=CTX)
    spec = model_spec(profile, variant, pairs)
    config = Qwen3Config(
        **spec, vocab_size=VOCAB, max_position_embeddings=CTX, use_cache=False,
        tie_word_embeddings=True, rope_theta=10000.0, bos_token_id=0, eos_token_id=1,
        rms_norm_eps=1e-6, attention_dropout=0.0, attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(config)
    residual_std = config.initializer_range / math.sqrt(2 * config.num_hidden_layers)
    for layer in model.model.layers:
        for projection in (layer.self_attn.o_proj, layer.mlp.down_proj):
            torch.nn.init.normal_(projection.weight, std=residual_std)
    if variant in COPY_VARIANTS:
        copy = Qwen3CopyForCausalLM(config)
        copy.model.load_state_dict(model.model.state_dict())
        model = copy
    return model


def budget(model, args, optimizers):
    tokens = args.total * args.lote * CTX
    params = sum(p.numel() for p in model.parameters())
    width, layers = (CONTROL["width"], CONTROL["layers"]) if args.perfil == "gpt-local" else (
        model.config.hidden_size, model.config.num_hidden_layers,
    )
    dense = 6 * params * tokens
    attention = 12 * width * layers * CTX * tokens
    muon = sum(opt.flops_per_step() for opt in optimizers if isinstance(opt, Muon)) * args.total
    # Forward and both backward matrix products, plus the score and mixture operations.
    copy = (6 * COPY_DIM + 32) * CTX * tokens if args.variante in COPY_VARIANTS else 0
    suffix = 64 * CTX * tokens if hasattr(model, "suffix_score") else 0
    tables = sum(p.numel() for p in model.pairs.parameters()) if hasattr(model, "pairs") else 0
    # Keep even the lookup tables in 6ND. Also reserve their indexing and AdamW.
    extras = 0
    if tables:
        extras = (16 * width + 128) * tokens + 32 * tables * args.total
    ema = 4 * params * args.total if args.ema else 0
    total = dense + attention + muon + copy + suffix + extras + ema
    if total > BUDGET:
        raise ValueError(f"Presupuesto excedido: {total:,} > {BUDGET:,}")
    result = dict(parametros=params, parametros_activos=params, tokens=tokens, flops=total,
                  flops_6nd=dense, flops_atencion_cuadrada=attention, flops_muon=muon)
    if copy:
        result["flops_cabeza_copia"] = copy
    if suffix:
        result["flops_sufijos"] = suffix
    if tables:
        result.update(parametros_activos=params - tables + 2 * model.config.pair_dim, flops_pares=extras)
    if ema:
        result["flops_ema"] = ema
    return result


def checkpoint_cuts(total):
    return {max(1, round(total * fraction)): f"ck_{round(100 * fraction):03d}"
            for fraction in CHECKPOINTS}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def model_state(model):
    state = model.state_dict()
    if next(model.parameters()).device.type == "privateuseone":
        # DirectML tiene almacenamiento opaco. Conserva el alias al copiar a CPU.
        state = {name: tensor.cpu() for name, tensor in state.items() if name != "lm_head.weight"}
        if hasattr(model, "lm_head"):
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return state


def optimizer_states(optimizers, device):
    states = [opt.state_dict() for opt in optimizers]
    if device.type == "privateuseone":
        for state in states:
            state["state"] = {
                index: {key: value.cpu() if torch.is_tensor(value) else value
                        for key, value in param_slots.items()}
                for index, param_slots in state["state"].items()
            }
    return states


@torch.no_grad()
def update_ema(model, ema, step, alpha):
    weight = max(1 / step, alpha)
    for name, parameter in model.named_parameters():
        if name in ema:
            ema[name].lerp_(parameter, weight)
        else:
            ema[name] = parameter.detach().clone()


def export_state(model, ema):
    if ema is None:
        return model_state(model)
    state = {key: value.cpu() for key, value in ema.items()}
    if model.config.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return state


def save_checkpoint(model, args, name, ema=None):
    path = args.salida / name
    if path.exists():
        return
    temp = args.salida / ("." + name)
    temp.mkdir(exist_ok=True)
    if args.perfil == "gpt-local":
        save_baseline_hf(model, temp, model_config=CONTROL)
    else:
        model.save_pretrained(temp, state_dict=export_state(model, ema), safe_serialization=True)
        PreTrainedTokenizerFast(
            tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
            clean_up_tokenization_spaces=False,
        ).save_pretrained(temp)
    temp.rename(path)


def get_device(name):
    if name == "directml":
        import torch_directml
        return torch_directml.device(), torch_directml.device_name(0).strip("\x00")
    if name == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA con BF16 no está disponible en este entorno.")
        return torch.device("cuda"), torch.cuda.get_device_name()
    return torch.device("cpu"), None


def loss_on_batch(model, chunk, profile, variant):
    inputs, targets = chunk[:, :-1], chunk[:, 1:]
    if variant in COPY_VARIANTS:
        return model(inputs, shift_labels=targets, loss_only=True).loss
    predictions = model(inputs)
    logits = predictions if profile == "gpt-local" else predictions.logits
    return F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1))


def make_optimizers(model, args, fused):
    return build_optimizers(model, optimizer_recipe(args), fused)


def optimizer_recipe(args):
    if args.variante in ECO_VARIANTS:
        return "eco"
    return "muon" if args.variante in ("copia", "sufijo") else args.receta


def stats(args, config, done, seconds, gpu, peak):
    compute = config["compute"]
    processed = {
        key: value // args.total * done if key == "tokens" or key.startswith("flops") else value
        for key, value in compute.items()
    }
    return dict(
        **processed, etapa="minigolfo", variante=args.perfil, receta=args.receta,
        parcial=args.perfil != "final" or args.pasos is not None or done != args.total,
        semilla=args.semilla, tokens_planificados=compute["tokens"],
        pasos=done, gpu=gpu, segundos=seconds, horas_gpu=seconds / 3600 if gpu else None,
        vram_max_gb=peak, tokens_por_s=done * args.lote * CTX / seconds,
        dataset=DATASET, revision=REVISION, torch=str(torch.__version__),
        como_se_cuentan_los_flops=config["metodo_flops"],
        hiperparametros={
            "modelo": config["modelo"], "optimizador": config["optimizador"], "lr_max": config["lr_max"],
            "lote": args.lote, "microbatch": args.microbatch, "contexto": CTX,
            "precision": "bf16" if args.dispositivo == "cuda" else "fp32",
            "ema_alpha": config.get("ema_alpha"),
        },
    )


def main():
    args = parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Este entrenador usa un único proceso.")
    torch.manual_seed(args.semilla)
    torch.set_num_threads(args.hilos)
    model = make_model(args.perfil, args.variante, args.pares)
    if args.presupuesto:
        print(json.dumps(budget(model, args, make_optimizers(model, args, False)), indent=2))
        return
    args.salida.mkdir(parents=True, exist_ok=True)
    lock = args.salida / ".entrenamiento.lock"
    try:
        with FileLock(lock, timeout=0):
            train(args, model, lock)
    except Timeout as exc:
        raise RuntimeError(f"Ya se está entrenando en {args.salida}.") from exc


def train(args, model, lock):
    device, gpu = get_device(args.dispositivo)
    model.to(device)
    if args.perfil != "gpt-local":
        model.tie_weights()
        if model.lm_head.weight is not model.model.embed_tokens.weight:
            raise RuntimeError("La cabeza y el embedding deben compartir pesos.")
    optimizers = make_optimizers(model, args, device.type == "cuda")
    compute = budget(model, args, optimizers)
    peaks = [[group["lr"] for group in opt.param_groups] for opt in optimizers]
    spec = CONTROL if args.perfil == "gpt-local" else model_spec(args.perfil, args.variante, args.pares)
    method = FLOPS_METHOD
    if args.variante in COPY_VARIANTS:
        method += " + (6 × ancho de copia + 32) × contexto × D para la cabeza de copia"
    if spec.get("suffix_copy"):
        method += " + 64 × contexto × D para cuatro coincidencias de sufijo"
    if spec.get("pair_dim"):
        method += (" + (16 × ancho + 128) × D + 32 × filas × dimensión × pasos para los pares"
                   " (ambas tablas completas incluidas también en 6ND)")
    ema = {} if args.ema else None
    if args.ema:
        method += " + 4 × N × pasos para EMA"
    if args.variante == "normuon":
        method += " con Q y K partidos por la mitad y una reserva para el segundo momento y las normas"
    config = dict(
        perfil=args.perfil, receta=args.receta, semilla=args.semilla, dispositivo=args.dispositivo,
        optimizador=optimizer_recipe(args), metodo_flops=method,
        gpu=gpu, microbatch=args.microbatch, lote=args.lote, contexto=CTX,
        pasos=args.total, prueba=args.pasos is not None, compile=args.compile,
        torch=str(torch.__version__), dataset=DATASET, revision=REVISION, data_sha256=DATA_SHA,
        tokenizer_sha256=TOKENIZER_SHA, lr_max=peaks, compute=compute,
        transformers=transformers.__version__, hilos=args.hilos,
        modelo=spec,
        cortes={str(step): name for step, name in checkpoint_cuts(args.total).items()},
        codigo={p.relative_to(ROOT).as_posix(): sha256(p) for p in (
            Path(__file__).resolve(), Path(__file__).with_name("optim.py"),
            Path(__file__).with_name("modeling_qwen3_copy.py"),
            ROOT / "baseline" / "model.py", ROOT / "baseline" / "train.py",
        )},
    )
    out = args.salida
    if ema is not None:
        config["ema_alpha"] = 0.005 if args.perfil == "final" else 0.1
    if args.variante in ECO_VARIANTS:
        config["entrenamiento_eco"] = {
            "matrices": "Muon", "pasos_momentum": 100, "momentum": [0.85, 0.95],
            "adamw_betas": list(optimizers[0].param_groups[0]["betas"]),
            "weight_decay": [[group["weight_decay"] for group in opt.param_groups] for opt in optimizers],
            "calendario": "WSD lineal", "warmup": warmup_steps(args.total, config["optimizador"]),
            "fraccion_descenso": 0.45, "lr_final_relativa": 0.03, "clip_grad_norm": 1.0,
        }
    config_path, resume = out / "configuracion.json", out / "resume.pt"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Configuración incompatible en {out}; usa otra --salida.")
    else:
        if any(path != lock for path in out.iterdir()):
            raise ValueError(f"Directorio de salida no vacío: {out}")
        write_json(config_path, config)
    start, elapsed, peak = 0, 0.0, None
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError(f"Estado incompatible en {resume}")
        start, elapsed, peak = saved["paso"], saved["segundos"], saved["vram_max_gb"]
        model.load_state_dict(saved["model"])
        if ema is not None:
            ema = {key: value.to(device) for key, value in saved["ema"].items()}
        for opt, state in zip(optimizers, saved["optimizers"], strict=True):
            opt.load_state_dict(state)
        del saved

    stop = args.hasta or args.total
    if start > stop:
        raise ValueError(f"La ejecución ya llegó al paso {start}, posterior a --hasta {stop}.")
    cuts = checkpoint_cuts(args.total)
    if start in cuts:
        save_checkpoint(model, args, cuts[start], ema)
    summary_path = out / "resumen.json"
    if start == stop and summary_path.exists():
        if json.loads(summary_path.read_text(encoding="utf-8"))["pasos"] == start:
            print(summary_path, flush=True)
            return
    path = args.datos or Path(hf_hub_download(DATASET, PARQUET, repo_type="dataset", revision=REVISION))
    count = stop * args.lote
    local = args.perfil != "final"
    rows = load_rows(path, HOLDOUT_START + HOLDOUT_ROWS if local else count)
    batch_loss = lambda chunk: loss_on_batch(model, chunk, args.perfil, args.variante)
    if args.compile:
        batch_loss = torch.compile(batch_loss)

    def precision():
        if device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    log_path = out / "log.jsonl"
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8").splitlines()
        kept = []
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            if row["paso"] <= start:
                kept.append(line + "\n")
        log_path.write_text("".join(kept), encoding="utf-8")
    print(json.dumps(config), flush=True)
    t0 = time.perf_counter()
    with log_path.open("a", encoding="utf-8") as log:
        for step in range(start, stop):
            scale = lr_scale(step, args.total, config["optimizador"])
            for opt, peak_rates in zip(optimizers, peaks, strict=True):
                opt.zero_grad(set_to_none=True)
                for group, peak_lr in zip(opt.param_groups, peak_rates, strict=True):
                    group["lr"] = peak_lr * scale
                    if isinstance(opt, Muon):
                        ramp = 100 if args.variante in ECO_VARIANTS else 300
                        group["momentum"] = min(0.95, 0.85 + step / (10 * ramp))
            batch = torch.from_numpy(rows[step * args.lote:(step + 1) * args.lote].astype(np.int64))
            losses = []
            for part in batch.split(args.microbatch):
                with precision():
                    loss = batch_loss(part.to(device)) * (len(part) / args.lote)
                loss.backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True,
                                           foreach=device.type == "cuda")
            for opt in optimizers:
                opt.step()
            done = step + 1
            if ema is not None:
                update_ema(model, ema, done, config["ema_alpha"])
            line = dict(paso=done, tokens=done * args.lote * CTX, perdida=torch.stack(losses).sum().item(),
                        lr_factor=scale, segundos=elapsed + time.perf_counter() - t0)
            print(json.dumps(line), file=log, flush=True)
            if done == 1 or done % (4 if local else 25) == 0 or done == stop:
                print(line, flush=True)
            if done in cuts or done % 100 == 0 or done == stop:
                if device.type == "cuda":
                    peak = max(peak or 0, torch.cuda.max_memory_allocated() / 2**30)
                temp = resume.with_suffix(".tmp")
                torch.save(dict(
                    config=config, paso=done, segundos=line["segundos"], vram_max_gb=peak,
                    ema={k: v.cpu() for k, v in ema.items()} if ema is not None else None,
                    model=model_state(model), optimizers=optimizer_states(optimizers, device),
                ), temp)
                temp.replace(resume)
                if done in cuts:
                    save_checkpoint(model, args, cuts[done], ema)

    seconds = elapsed + time.perf_counter() - t0 if start < stop else max(elapsed, 1e-6)
    summary = stats(args, config, stop, seconds, gpu, peak)
    if local and stop == args.total:
        model.eval()
        if ema is not None:
            model.load_state_dict(export_state(model, ema))
        validation = torch.from_numpy(rows[HOLDOUT_START:HOLDOUT_START + HOLDOUT_ROWS].astype(np.int64))
        with torch.no_grad(), precision():
            summary["perdida_validacion_local"] = sum(
                batch_loss(part.to(device)).item() * len(part)
                for part in validation.split(args.microbatch)
            ) / len(validation)
    write_json(out / "resumen.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
