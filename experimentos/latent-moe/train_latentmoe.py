"""Strict sequential Minigolfo training and self-contained HF export.

Adapted from Iznardo, alberti-v3 (CervantesLabs/parametro-golfo PR #159).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from flops_audit import MINIGOLFO_CAP, audit_flops
from modeling_latentmoe import PRESETS, LatentMoEForCausalLM, make_preset_config
from optim_latentmoe import NorMuonV4Optim

DATA_REPO = "rubenfb23/parametro-golfo-train"
DATA_REV = "afaac338583a34e7437504a26f2bfb12f7424285"
SHARD_SHAS = {
    0: "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
}
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
    "1dc2be8e9559c217e6f86f5cdc2208691b317ba5/tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
SEQ_LEN = 1000

LANG_Q = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}
LANG_P = {"es": 0.70, "ca": 0.10, "gl": 0.10, "eu": 0.10}
LANG_R = {"es": 4.347, "ca": 3.452, "gl": 4.014, "eu": 3.567}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tok_path = cache_dir / "tokenizer.json"
    if tok_path.is_file() and sha256_file(tok_path) == TOKENIZER_SHA256:
        return tok_path
    tmp = tok_path.with_name(f"tokenizer.{os.getpid()}.tmp")
    local = SCRIPT_DIR.parent.parent / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    if local.is_file():
        shutil.copyfile(local, tmp)
    else:
        urllib.request.urlretrieve(TOKENIZER_URL, tmp)
    got = sha256_file(tmp)
    if got != TOKENIZER_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Tokenizer SHA256 mismatch: {got}")
    os.replace(tmp, tok_path)
    return tok_path


def ensure_shard_cache(cache_dir: Path, shard: int = 0) -> tuple[Path, Path, Path, int]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    ready = cache_dir / f"shard_{shard}.json"
    tok_f = cache_dir / f"shard_{shard}_tokens.uint16"
    lang_f = cache_dir / f"shard_{shard}_lang.int8"
    wiki_f = cache_dir / f"shard_{shard}_wiki.uint8"
    if ready.is_file() and tok_f.is_file() and lang_f.is_file() and wiki_f.is_file():
        meta = json.loads(ready.read_text(encoding="utf-8"))
        return tok_f, lang_f, wiki_f, int(meta["num_rows"])

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    fname = f"data/train-{shard:05d}-of-00004.parquet"
    p = Path(hf_hub_download(DATA_REPO, fname, repo_type="dataset", revision=DATA_REV))
    if shard in SHARD_SHAS and sha256_file(p) != SHARD_SHAS[shard]:
        raise ValueError(f"Shard {shard} SHA mismatch on {p}")

    tbl = pq.read_table(p, columns=["tokens", "lang", "source"])
    toks = tbl.column("tokens").combine_chunks().flatten().to_numpy().reshape(-1, SEQ_LEN + 1).astype(np.uint16)
    n = toks.shape[0]
    langs = ("es", "ca", "gl", "eu")
    lids = np.array([langs.index(v.lower()) for v in tbl["lang"].to_pylist()], dtype=np.int8)
    is_w = np.array(["wiki" in v.lower() for v in tbl["source"].to_pylist()], dtype=np.uint8)

    pid = os.getpid()
    t_tmp = cache_dir / f"shard_{shard}_tokens.{pid}.tmp"
    l_tmp = cache_dir / f"shard_{shard}_lang.{pid}.tmp"
    w_tmp = cache_dir / f"shard_{shard}_wiki.{pid}.tmp"
    toks.tofile(t_tmp)
    lids.tofile(l_tmp)
    is_w.tofile(w_tmp)
    os.replace(t_tmp, tok_f)
    os.replace(l_tmp, lang_f)
    os.replace(w_tmp, wiki_f)
    r_tmp = cache_dir / f"shard_{shard}.{pid}.json.tmp"
    r_tmp.write_text(json.dumps({"shard": shard, "num_rows": n}) + "\n", encoding="utf-8")
    os.replace(r_tmp, ready)
    return tok_f, lang_f, wiki_f, n


def open_prefix(cache_dir: Path, max_rows: int):
    tok, lang, wiki, n = ensure_shard_cache(cache_dir)
    if not 0 < max_rows <= min(n, 500_000):
        raise ValueError("Minigolfo uses only the first 500,000 rows of shard 0")
    return (
        np.memmap(tok, dtype=np.uint16, mode="r", shape=(max_rows, SEQ_LEN + 1)),
        np.memmap(lang, dtype=np.int8, mode="r", shape=(max_rows,)),
        np.memmap(wiki, dtype=np.uint8, mode="r", shape=(max_rows,)),
    )


def ensure_val_proxy(cache_dir: Path, tok_path: Path, per_lang_wiki: int = 400, per_lang_web: int = 100) -> dict:
    """Zero-contamination stratified validation proxy from the tail of shard 3."""
    vp = cache_dir / "val_proxy_v1.npz"
    if not vp.is_file():
        # Read only Parquet row groups overlapping the last 100k rows.
        # The proxy never enters the training memmap or row weights.
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        path = f"datasets/{DATA_REPO}@{DATA_REV}/data/train-00003-of-00004.parquet"
        with fs.open(path, "rb") as stream:
            parquet = pq.ParquetFile(stream)
            start = max(0, parquet.metadata.num_rows - 100_000)
            offset = 0
            for i in range(parquet.num_row_groups):
                size = parquet.metadata.row_group(i).num_rows
                if offset + size > start:
                    break
                offset += size
            tail = parquet.read_row_groups(
                list(range(i, parquet.num_row_groups)), columns=["tokens", "lang", "source"]
            ).slice(start - offset)
        langs = ("es", "ca", "gl", "eu")
        l_mm = np.array([langs.index(v.lower()) for v in tail["lang"].to_pylist()], dtype=np.int8)
        w_mm = np.array(["wiki" in v.lower() for v in tail["source"].to_pylist()], dtype=np.int8)
        counts = {(li, wi): 0 for li in range(4) for wi in (0, 1)}
        limits = {1: per_lang_wiki, 0: per_lang_web}
        picked = []
        for idx in range(len(l_mm)):
            li, wi = int(l_mm[idx]), int(w_mm[idx])
            if counts[(li, wi)] < limits[wi]:
                counts[(li, wi)] += 1
                picked.append(idx)
                if all(counts[(a, b)] >= limits[b] for a in range(4) for b in (0, 1)):
                    break
        sel = np.array(picked, dtype=np.int64)
        if len(picked) != 4 * (per_lang_web + per_lang_wiki):
            raise ValueError(f"Insufficient validation rows: {counts}")
        val_toks = np.array(tail["tokens"].take(sel).to_pylist(), dtype=np.int32)
        val_lids = np.array(l_mm[sel], dtype=np.int8)
        val_is_w = np.array(w_mm[sel], dtype=np.int8)
        raw = json.loads(tok_path.read_text(encoding="utf-8"))
        vocab = raw["model"]["vocab"]
        blen = np.zeros(len(vocab), dtype=np.float32)
        for tok_str, tid in vocab.items():
            blen[tid] = 0.0 if tid <= 1 else float(len(tok_str))
        row_bytes = blen[val_toks[:, 1:]].sum(axis=1).astype(np.float64)
        tmp = cache_dir / f"val_proxy_v1.{os.getpid()}.tmp.npz"
        np.savez(tmp, tokens=val_toks, lids=val_lids, is_wiki=val_is_w, row_bytes=row_bytes)
        os.replace(tmp, vp)
    z = np.load(vp)
    return {k: z[k] for k in ("tokens", "lids", "is_wiki", "row_bytes")}


def _gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def compute_lex_v4_tables(
    tok_path: Path, bytelevel_utf8: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic canonical, 3-char suffix, 3-char prefix, and 4-char suffix ID tables from tokenizer.json.

    When bytelevel_utf8=True (Wave 5/6), decodes GPT-2 ByteLevel BPE bytes to strict UTF-8
    before NFKC + leading-space strip + casefold, recovering accented Iberian pairs (á/Á, ó/Ó, í/Í, ñ/Ñ)
    while keeping incomplete UTF-8 byte fragments distinct.
    """
    vocab = json.loads(tok_path.read_text(encoding="utf-8"))["model"]["vocab"]
    u2b = _gpt2_unicode_to_bytes() if bytelevel_utf8 else None
    canon_map: dict[str, int] = {}
    suf_map: dict[str, int] = {}
    pref_map: dict[str, int] = {}
    suf4_map: dict[str, int] = {}
    nxt_c, nxt_s, nxt_p, nxt_s4 = 2, 2, 2, 2
    c_tbl = [0] * len(vocab)
    s_tbl = [0] * len(vocab)
    p_tbl = [0] * len(vocab)
    s4_tbl = [0] * len(vocab)
    for tok_s, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid <= 1:
            c_tbl[tid] = tid
            s_tbl[tid] = tid
            p_tbl[tid] = tid
            s4_tbl[tid] = tid
            continue
        if bytelevel_utf8 and u2b is not None:
            try:
                raw_b = bytes(u2b[ch] for ch in tok_s)
                decoded = raw_b.decode("utf-8", errors="strict")
                c = unicodedata.normalize("NFKC", decoded).lstrip(" \t\n\r").casefold().strip()
                if not c:
                    c = decoded.casefold()
                sf = c[-3:] if len(c) >= 3 else c
                pf = c[:3] if len(c) >= 3 else c
                sf4 = c[-4:] if len(c) >= 4 else c
            except (KeyError, UnicodeDecodeError):
                # Incomplete UTF-8 fragment: keep unique identity to avoid false collisions
                c = f"__raw_frag_{tid}"
                sf = c
                pf = c
                sf4 = c
        else:
            c = unicodedata.normalize("NFKC", tok_s).replace("\u0120", "").replace("\u2581", "").lower().strip()
            if not c:
                c = tok_s
            sf = c[-3:] if len(c) >= 3 else c
            pf = c[:3] if len(c) >= 3 else c
            sf4 = c[-4:] if len(c) >= 4 else c
        if c not in canon_map:
            canon_map[c] = nxt_c
            nxt_c += 1
        if sf not in suf_map:
            suf_map[sf] = nxt_s
            nxt_s += 1
        if pf not in pref_map:
            pref_map[pf] = nxt_p
            nxt_p += 1
        if sf4 not in suf4_map:
            suf4_map[sf4] = nxt_s4
            nxt_s4 += 1
        c_tbl[tid] = canon_map[c]
        s_tbl[tid] = suf_map[sf]
        p_tbl[tid] = pref_map[pf]
        s4_tbl[tid] = suf4_map[sf4]
    return (
        torch.tensor(c_tbl, dtype=torch.long),
        torch.tensor(s_tbl, dtype=torch.long),
        torch.tensor(p_tbl, dtype=torch.long),
        torch.tensor(s4_tbl, dtype=torch.long),
    )


def compute_row_weights(
    lids: np.ndarray,
    is_w: np.ndarray,
    lang_alpha: float,
    byte_lang_beta: float,
    wiki_boost: float,
) -> np.ndarray:
    idx_to_lang = ("es", "ca", "gl", "eu")
    lw_arr = np.array(
        [
            ((LANG_Q[l] / LANG_P[l]) ** lang_alpha) * ((LANG_R["es"] / LANG_R[l]) ** byte_lang_beta)
            for l in idx_to_lang
        ],
        dtype=np.float32,
    )
    rw = lw_arr[lids].copy()
    if wiki_boost != 1.0:
        rw *= np.where(is_w.astype(bool), np.float32(wiki_boost), np.float32(1.0))
    rw /= max(1e-8, float(rw.mean()))
    return rw


@torch.no_grad()
def eval_val_proxy(net: LatentMoEForCausalLM, state_dict: dict, val_bundle: dict, device: str, batch_size: int = 16) -> dict:
    backup = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state_dict, strict=True)
    net.eval()
    toks, lids, is_w, row_bytes = (
        val_bundle["tokens"],
        val_bundle["lids"],
        val_bundle["is_wiki"],
        val_bundle["row_bytes"],
    )
    n = toks.shape[0]
    nll_sums = np.zeros(n, dtype=np.float64)
    for pos in range(0, n, batch_size):
        end = min(n, pos + batch_size)
        b_tok = torch.from_numpy(toks[pos:end]).to(device, dtype=torch.long)
        ids_in, y_tg = b_tok[:, :-1], b_tok[:, 1:]
        with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.no_grad():
            _, tok_nll = net.objective(ids_in, y_tg)
        nll_sums[pos:end] = (tok_nll * (y_tg > 1).float()).sum(dim=-1).cpu().numpy().astype(np.float64)
    net.load_state_dict(backup, strict=True)
    net.train()

    ln2 = math.log(2.0)
    langs = ("es", "ca", "gl", "eu")
    out: dict = {"wiki": {}, "web": {}, "exam_mix": {}}
    for li, lang in enumerate(langs):
        for dom_name, dom_val in (("wiki", 1), ("web", 0)):
            m = (lids == li) & (is_w == dom_val)
            out[dom_name][lang] = round(float(nll_sums[m].sum()) / (ln2 * max(1.0, float(row_bytes[m].sum()))), 6)
        out["exam_mix"][lang] = round(0.824 * out["wiki"][lang] + 0.176 * out["web"][lang], 6)
    for grp in ("wiki", "web", "exam_mix"):
        dg = out[grp]
        out[f"weighted_{grp}"] = round(0.40 * dg["es"] + 0.20 * dg["ca"] + 0.20 * dg["gl"] + 0.20 * dg["eu"], 6)
    out["proxy_bpb_exam"] = out["weighted_exam_mix"]
    return out


def save_hf_checkpoint(net: LatentMoEForCausalLM, state_dict: dict, tok_path: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    net.save_pretrained(tmp, state_dict=state_dict, safe_serialization=True)
    shutil.copyfile(tok_path, tmp / "tokenizer.json")
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<bos>",
        "eos_token": "<eos>",
        "clean_up_tokenization_spaces": False,
    }
    (tmp / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(SCRIPT_DIR / "modeling_latentmoe.py", tmp / "modeling_latentmoe.py")
    cfg_p = tmp / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "modeling_latentmoe.LatentMoEConfig",
        "AutoModelForCausalLM": "modeling_latentmoe.LatentMoEForCausalLM",
    }
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def save_snapshot(dst_file: Path, step: int, elapsed_s: float, net: LatentMoEForCausalLM, ema: dict | None, opt):
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "elapsed_s": float(elapsed_s),
        "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "ema": ({k: v.detach().cpu() for k, v in ema.items()} if ema is not None else None),
        "opt": opt.state_dict(),
    }
    tmp = dst_file.with_name(dst_file.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, dst_file)


def load_snapshot(src_file: Path, net: LatentMoEForCausalLM, ema: dict | None, opt, device: str):
    payload = torch.load(src_file, map_location=device, weights_only=False)
    net.load_state_dict(payload["model"], strict=True)
    if ema is not None and payload.get("ema") is not None:
        for k, v in payload["ema"].items():
            ema[k].copy_(v.to(device))
    opt.load_state_dict(payload["opt"], device)
    return int(payload["step"]), float(payload.get("elapsed_s", 0.0))


def build_optimizer_for_preset(preset: str, net: LatentMoEForCausalLM, args: argparse.Namespace):
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset}")
    return NorMuonV4Optim(
        net, batch=args.batch, lr_matrix=args.lr_matrix, lr_tokens=args.lr_tokens,
        lr_pairs=args.lr_pairs, lr_head=args.lr_head, lr_scalar=args.lr_scalar,
        lr_attnres_q=args.lr_attnres_q,
        wd_matrix=args.wd_matrix, wd_tokens=args.wd_tokens, wd_pairs=args.wd_pairs,
        wd_head=args.wd_head, ns_iters=5, expert_ns_iters=3,
        warmup=max(1, round(30 * (25.0 / args.batch))),
        ramp=max(1, round(1000 * (25.0 / args.batch))),
        decay_frac=args.decay_frac, decay_shape=args.decay_shape, floor=args.lr_floor,
        cautious_wd=True, use_ademamix=True, ademamix_alpha=args.ademamix_alpha,
        ademamix_beta3=args.ademamix_beta3,
    ), "normuon_v4+ademamix"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Train Minigolfo Alberti-v3 and LatentMoE")
    ap.add_argument("--preset", choices=tuple(PRESETS), required=True)
    ap.add_argument("--moe-latent-norm", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/vol/cache"))
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--max-rows", type=int, default=500_000, help="500000 for full Minigolfo; e.g. 125000 for 25% proxy")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--micro", type=int, help="Defaults to batch for Alberti, at most 10 for LatentMoE")
    ap.add_argument("--cuts", type=str, default="10,25,50,75,100")
    ap.add_argument("--ademamix-alpha", type=float, default=4.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.999)
    ap.add_argument("--lr-matrix", type=float, default=0.012)
    ap.add_argument("--lr-tokens", type=float, default=0.008)
    ap.add_argument("--lr-pairs", type=float, default=0.008)
    ap.add_argument("--lr-head", type=float, default=0.0016)
    ap.add_argument("--lr-scalar", type=float, default=0.006)
    ap.add_argument("--lr-attnres-q", type=float, default=None, help="Dedicated LR for Block AttnRes queries attnres_q_* (defaults to --lr-scalar)")
    ap.add_argument("--wd-matrix", type=float, default=0.02)
    ap.add_argument("--wd-tokens", type=float, default=0.0)
    ap.add_argument("--wd-pairs", type=float, default=0.0)
    ap.add_argument("--wd-head", type=float, default=0.02)
    ap.add_argument("--decay-frac", type=float, default=0.4)
    ap.add_argument("--decay-shape", choices=("sqrt", "linear", "cosine"), default="sqrt")
    ap.add_argument("--lr-floor", type=float, default=0.005)
    ap.add_argument("--ema-rate", type=float, default=None, help="Defaults to 0.002 with positive LR floor")
    ap.add_argument("--router-gamma", type=float, default=0.005, help="Aux-loss-free router bias update step")
    ap.add_argument("--router-freeze-frac", type=float, default=0.9, help="Fraction of training after which router bias is frozen")
    # Optional smooth loss ramp (PR #82 Picaro style, strict sequential order)
    ap.add_argument("--smooth-ramp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lang-alpha", type=float, default=0.6)
    ap.add_argument("--byte-lang-beta", type=float, default=0.5)
    ap.add_argument("--wiki-boost", type=float, default=1.6)
    ap.add_argument("--cool-lang-alpha", type=float, default=0.85)
    ap.add_argument("--cool-byte-beta", type=float, default=0.70)
    ap.add_argument("--cool-wiki-boost", type=float, default=2.80)
    # Cooldown branching & runtime
    ap.add_argument("--save-branch-pct", type=int, default=0)
    ap.add_argument("--branch-from", type=Path, default=None)
    ap.add_argument("--eval-proxy", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--save-raw-ck100", action="store_true")
    return ap


def run_training(args: argparse.Namespace) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    args.out.mkdir(parents=True, exist_ok=True)
    batch = args.batch
    micro = args.micro
    if micro is None:
        micro = batch if args.preset == "alberti_v3" else math.gcd(batch, 10)
    if batch <= 0 or micro <= 0 or batch % micro or not 0 < args.max_rows <= 500_000 or args.max_rows % batch:
        raise ValueError("Require 0 < rows <= 500k, a whole number of batches and microbatches")
    steps = args.max_rows // batch
    tok_path = ensure_tokenizer(args.cache_dir)
    train_rows, lids, is_wiki = open_prefix(args.cache_dir, args.max_rows)
    if args.smooth_ramp:
        row_weights = compute_row_weights(lids, is_wiki, args.lang_alpha, args.byte_lang_beta, args.wiki_boost)
        row_weights_cool = compute_row_weights(
            lids, is_wiki, args.cool_lang_alpha, args.cool_byte_beta, args.cool_wiki_boost
        )
    else:
        row_weights = np.ones(args.max_rows, dtype=np.float32)
    router_bal_weights = compute_row_weights(lids, is_wiki, lang_alpha=1.0, byte_lang_beta=0.35, wiki_boost=1.0)

    val_bundle = ensure_val_proxy(args.cache_dir, tok_path) if args.eval_proxy else None

    torch.manual_seed(args.seed)
    cfg = make_preset_config(args.preset, moe_latent_norm=args.moe_latent_norm)
    net = LatentMoEForCausalLM(cfg).to(device).train()
    if cfg.lex_v4_tables > 0:
        c_tbl, s_tbl, p_tbl, s4_tbl = compute_lex_v4_tables(tok_path, bytelevel_utf8=True)
        net.canon_table.copy_(c_tbl.to(device))
        net.suffix_table.copy_(s_tbl.to(device))
        if hasattr(net, "prefix_table"):
            net.prefix_table.copy_(p_tbl.to(device))
        if hasattr(net, "suffix4_table"):
            net.suffix4_table.copy_(s4_tbl.to(device))
    opt, opt_kind = build_optimizer_for_preset(args.preset, net, args)

    eff_floor = opt.floor
    default_ema = 0.0020 if eff_floor > 0.0 else 0.0
    ema_rate = args.ema_rate if args.ema_rate is not None else default_ema
    use_ema = ema_rate > 0.0
    ema = {k: v.clone() for k, v in net.state_dict().items()} if use_ema else None

    cut_pcts = [int(x) for x in args.cuts.split(",") if x.strip()]
    cuts = {max(1, steps * p // 100): p for p in cut_pcts}
    branch_step = max(1, steps * args.save_branch_pct // 100) if args.save_branch_pct > 0 else -1
    diag_steps = (
        sum(1 for s in range(1, steps + 1) if (s <= 3 or s % 100 == 0 or s in cuts or s == steps))
        if cfg.block_attnres
        else 0
    )

    # Audit exact FLOPs for this run (strictly <= 3e17!)
    budget_run = audit_flops(net, opt, batch, steps, SEQ_LEN, device, use_ema=use_ema, diag_steps=diag_steps)
    print("BUDGET_RUN:", json.dumps(budget_run), flush=True)
    cap = 297_000_000_000_000_000 if args.preset in ("latentmoe_a25", "latentmoe_a2") else MINIGOLFO_CAP
    if budget_run["flops_reported"] > cap:
        raise ValueError(f"{args.preset} exceeds its FLOPs budget: {budget_run['flops_reported']} > {cap}")

    start_step, elapsed_prev = 0, 0.0
    resume_file = args.out / "_resume" / "state.pt"
    if resume_file.is_file():
        start_step, elapsed_prev = load_snapshot(resume_file, net, ema, opt, device)
        print(f"RESUMED from step {start_step}/{steps}", flush=True)
    elif args.branch_from is not None and args.branch_from.is_file():
        start_step, elapsed_prev = load_snapshot(args.branch_from, net, ema, opt, device)
        print(f"BRANCHED from {args.branch_from} at step {start_step}/{steps} (elapsed_prev={elapsed_prev:.1f}s)", flush=True)

    use_compile = (not args.no_compile) and device.startswith("cuda")
    obj_fn = torch.compile(net.objective, dynamic=False) if use_compile else net.objective

    meta = {
        "preset": args.preset,
        "optimizer": opt_kind,
        "lr_attnres_q": args.lr_attnres_q if args.lr_attnres_q is not None else args.lr_scalar,
        "use_ema": use_ema,
        "ema_rate": ema_rate,
        "smooth_ramp": args.smooth_ramp,
        "seed": args.seed,
        "batch": batch,
        "steps": steps,
        "tokens": steps * batch * SEQ_LEN,
        "budget_run": budget_run,
        "micro": micro,
        "config": cfg.to_dict(),
    }
    (args.out / "receta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sd_ref = net.state_dict()
    float_keys = [k for k, v in sd_ref.items() if v.is_floating_point()]
    params = [sd_ref[k] for k in float_keys]
    ema_vals = [ema[k] for k in float_keys] if ema is not None else None
    t0 = time.monotonic()
    last_save = t0

    lang_sum = [0.0, 0.0, 0.0, 0.0]
    lang_cnt = [0, 0, 0, 0]
    cum_real_assign = 0.0
    cum_real_toks = 0.0
    win_real_assign = 0.0
    win_real_toks = 0.0
    attnres_q_grad_peak = 0.0
    attnres_ent_min_seen = 1.0
    last_attnres_diag = None
    if cfg.block_attnres and start_step > 0 and (args.out / "log.jsonl").is_file():
        for raw_ln in (args.out / "log.jsonl").read_text(encoding="utf-8").splitlines():
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                prev_rec = json.loads(raw_ln)
            except json.JSONDecodeError:
                continue
            if int(prev_rec.get("step", 0)) > start_step:
                continue
            prev_diag = prev_rec.get("attnres_diag")
            if isinstance(prev_diag, dict):
                qg = prev_diag.get("q_grad_l2_preclip", prev_diag.get("q_grad_l2"))
                if qg is not None:
                    attnres_q_grad_peak = max(attnres_q_grad_peak, float(qg))
                emin = prev_diag.get("mix_ent_norm_min")
                if emin is not None:
                    attnres_ent_min_seen = min(attnres_ent_min_seen, float(emin))
                last_attnres_diag = prev_diag

    with (args.out / "log.jsonl").open("a" if start_step > 0 else "w", buffering=1, encoding="utf-8") as stream:
        for i in range(start_step, steps):
            step = i + 1
            net.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            unw_acc = 0.0

            s_idx, e_idx = i * batch, step * batch
            tok_np = np.asarray(train_rows[s_idx:e_idx], dtype=np.int64)
            rw_np = row_weights[s_idx:e_idx]
            frac_step = step / max(1.0, float(steps))
            if args.smooth_ramp:
                # Wave 5 2-phase Domain Annealing:
                # 0->60%: smooth ramp 1.0 -> (0.60, 0.50, 1.60); 60%->100%: smooth ramp -> (0.85, 0.70, 2.80)
                if frac_step <= 0.60:
                    p1 = frac_step / 0.60
                    rw_np = ((1.0 - p1) + p1 * rw_np).astype(np.float32)
                else:
                    p2 = min(1.0, (frac_step - 0.60) / 0.40)
                    rw_c = row_weights_cool[s_idx:e_idx]
                    rw_np = ((1.0 - p2) * rw_np + p2 * rw_c).astype(np.float32)
            z_scale = 1.0 - 0.5 * max(0.0, (frac_step - 0.60) / 0.40)
            z_scale_t = torch.tensor(z_scale, device=device, dtype=torch.float32)
            rbw_np = router_bal_weights[s_idx:e_idx]
            lid_np = lids[s_idx:e_idx]

            for m0 in range(0, batch, micro):
                m1 = m0 + micro
                b_tok = torch.from_numpy(tok_np[m0:m1]).to(device, dtype=torch.long, non_blocking=True)
                b_rw = torch.from_numpy(rw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                b_rbw = torch.from_numpy(rbw_np[m0:m1]).to(device, dtype=torch.float32, non_blocking=True)
                with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.enable_grad():
                    part, tok_nll = obj_fn(
                        b_tok[:, :-1],
                        b_tok[:, 1:],
                        row_weights=b_rw,
                        global_rw_norm=True,
                        z_loss_scale=z_scale_t,
                        router_row_weights=b_rbw,
                    )
                    scaled = part * (micro / batch)
                scaled.backward()
                loss_acc += scaled.detach()
                rn = tok_nll.mean(dim=-1).cpu().numpy()
                unw_acc += float(rn.mean()) * (micro / batch)
                for lv, nv in zip(lid_np[m0:m1], rn):
                    lang_sum[int(lv)] += float(nv)
                    lang_cnt[int(lv)] += 1

            is_log_step = (step <= 3 or step % 100 == 0 or step in cuts or step == steps)
            attnres_q_stats = None
            if cfg.block_attnres and is_log_step:
                with torch.no_grad():
                    q_params = [net.attnres_q_attn, net.attnres_q_mlp, net.attnres_q_out]
                    g_sq = 0.0
                    g_row_max = 0.0
                    for qp in q_params:
                        if qp.grad is not None:
                            gf = qp.grad.detach().float()
                            g_sq += float(gf.pow(2).sum().item())
                            row_n = gf.norm(dim=-1)
                            g_row_max = max(g_row_max, float(row_n.max().item()))
                    q_g_l2 = math.sqrt(g_sq)
                    attnres_q_grad_peak = max(attnres_q_grad_peak, q_g_l2)
                    attnres_q_stats = {
                        "q_grad_l2_preclip": round(q_g_l2, 4),
                        "q_grad_row_max_preclip": round(g_row_max, 4),
                    }

            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            lr = opt.step(i, steps)
            if cfg.moe_layers:
                if cfg.moe_null_experts > 0:
                    ra, rt = net.pop_real_expert_stats()
                    cum_real_assign += ra
                    cum_real_toks += rt
                    win_real_assign += ra
                    win_real_toks += rt
                g_max = args.router_gamma
                f_end = args.router_freeze_frac
                f_start = max(0.0, f_end - (0.05 if f_end >= 0.85 else 0.10))
                frac = i / max(1, steps - 1)
                if frac < f_start:
                    gamma = g_max
                elif frac < f_end:
                    gamma = g_max * (f_end - frac) / max(1e-6, f_end - f_start)
                else:
                    gamma = 0.0
                net.update_router_biases(gamma)

            if ema_vals is not None:
                alpha = max(1.0 / step, ema_rate)
                torch._foreach_lerp_(ema_vals, params, alpha)

            if step == branch_step:
                b_path = args.out / f"branch_{args.save_branch_pct}" / "state.pt"
                save_snapshot(b_path, step, elapsed_prev + (time.monotonic() - t0), net, ema, opt)
                print(f"Saved cooldown branch snapshot at step {step}/{steps} -> {b_path}", flush=True)

            if is_log_step:
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                elapsed = elapsed_prev + (time.monotonic() - t0)
                rec = {
                    "step": step,
                    "tokens": step * batch * SEQ_LEN,
                    "loss": round(float(loss_acc), 5),
                    "unw_nll": round(unw_acc, 5),
                    "lang_nll": {
                        l: round(lang_sum[k] / max(1, lang_cnt[k]), 5)
                        for k, l in enumerate(("es", "ca", "gl", "eu"))
                    },
                    "grad": round(float(grad), 4),
                    "lr": round(lr, 7),
                    "sec": round(elapsed, 2),
                    "vram_gib": round(
                        (torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0,
                        2,
                    ),
                }
                if cfg.block_attnres:
                    diag = dict(attnres_q_stats or {})
                    with torch.no_grad():
                        q_params = [net.attnres_q_attn, net.attnres_q_mlp, net.attnres_q_out]
                        p_sq = sum(float(qp.detach().float().pow(2).sum().item()) for qp in q_params)
                        p_abs_max = max(float(qp.detach().float().abs().max().item()) for qp in q_params)
                    diag["q_param_l2_poststep"] = round(math.sqrt(p_sq), 4)
                    diag["q_param_abs_max_poststep"] = round(p_abs_max, 4)
                    diag["mix_sample_rows"] = 1
                    diag["timing"] = "q_grad=pre_clip; q_param+mix=post_step"
                    with torch.autocast(device, torch.bfloat16) if device.startswith("cuda") else torch.no_grad():
                        mix_diag = net.collect_attnres_diagnostics(b_tok[:1, :-1])
                    if mix_diag is not None:
                        diag.update(mix_diag)
                        attnres_ent_min_seen = min(attnres_ent_min_seen, float(mix_diag["mix_ent_norm_min"]))
                    rec["attnres_diag"] = diag
                    last_attnres_diag = diag
                if cfg.moe_null_experts > 0 and win_real_toks > 0:
                    rec["real_k_mean"] = round(win_real_assign / win_real_toks, 3)
                    win_real_assign, win_real_toks = 0.0, 0.0
                lang_sum, lang_cnt = [0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0]
                line = json.dumps(rec)
                print(line, file=stream)
                print(line, flush=True)
                if step < steps and (time.monotonic() - last_save) >= 600.0:
                    save_snapshot(resume_file, step, elapsed, net, ema, opt)
                    last_save = time.monotonic()

            if step in cuts:
                ck_name = f"ck_{cuts[step]:03d}"
                export_sd = ema if ema is not None else net.state_dict()
                save_hf_checkpoint(net, export_sd, tok_path, args.out / ck_name)
                if args.save_raw_ck100 and cuts[step] == 100 and ema is not None:
                    save_hf_checkpoint(net, net.state_dict(), tok_path, args.out / "ck_100_raw")
                print(f"Saved HF checkpoint {ck_name}", flush=True)

    elapsed = elapsed_prev + (time.monotonic() - t0)
    proxy_res = None
    if val_bundle is not None:
        t_ev = time.monotonic()
        eval_sd = ema if ema is not None else net.state_dict()
        proxy_main = eval_val_proxy(net, eval_sd, val_bundle, device)
        proxy_res = {"main": proxy_main, "eval_s": round(time.monotonic() - t_ev, 2)}
        if args.save_raw_ck100 and ema is not None:
            proxy_res["raw"] = eval_val_proxy(net, net.state_dict(), val_bundle, device)
        (args.out / "proxy_eval.json").write_text(json.dumps(proxy_res, indent=2) + "\n", encoding="utf-8")
        print("PROXY_EVAL:", json.dumps(proxy_main), flush=True)

    if resume_file.parent.exists():
        shutil.rmtree(resume_file.parent, ignore_errors=True)

    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    vram_max = round((torch.cuda.max_memory_allocated() / (1 << 30)) if device.startswith("cuda") else 0.0, 2)
    summary = {
        **meta,
        "gpu": gpu_name,
        "horas_gpu": round(elapsed / 3600.0, 4),
        "tokens_por_s": round(((steps - start_step) * batch * SEQ_LEN) / max(1e-6, time.monotonic() - t0), 1),
        "vram_max_gb": vram_max,
        "elapsed_s": round(elapsed, 2),
        "proxy_eval": proxy_res,
    }
    if cfg.moe_null_experts > 0 and cum_real_toks > 0:
        summary["null_experts_runtime_real_k_mean"] = round(cum_real_assign / cum_real_toks, 4)
    if cfg.block_attnres:
        summary["attnres_diag_summary"] = {
            "q_grad_l2_peak": round(attnres_q_grad_peak, 4),
            "mix_ent_norm_min_seen": round(attnres_ent_min_seen, 4),
            "final": last_attnres_diag,
        }
    (args.out / "resumen.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    del net, ema, opt
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    run_training(build_parser().parse_args())
