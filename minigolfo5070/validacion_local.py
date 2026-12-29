"""Compara checkpoints locales de copia sobre las mismas filas sin consultar el examen."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minigolfo5070.train import CTX, HOLDOUT_START, load_rows


@torch.inference_mode()
def evaluate(run, rows, cut, live=False):
    summary = json.loads((run / "resumen.json").read_text(encoding="utf-8"))
    if not summary["parcial"] or summary["tokens_planificados"] > HOLDOUT_START * CTX:
        raise ValueError(f"{run} no es una prueba local con validación reservada")
    # Solo para directorios propios, con el adaptador revisado.
    model = AutoModelForCausalLM.from_pretrained(
        run / cut, local_files_only=True, trust_remote_code=True, attn_implementation="sdpa"
    ).eval()
    if live:
        state = torch.load(run / "resume.pt", map_location="cpu", weights_only=True)
        if cut != "ck_100" or state["paso"] != state["config"]["pasos"] or not state.get("ema"):
            raise ValueError("--vivos requiere una ejecución terminada con EMA y ck_100")
        model.load_state_dict(state["model"])
    return np.array([
        model(row[:, :-1], shift_labels=row[:, 1:], loss_only=True).loss.item()
        for row in rows.split(1)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--datos", type=Path, required=True)
    parser.add_argument("--filas", type=int, default=256)
    parser.add_argument("--corte", default="ck_100")
    parser.add_argument("--hilos", type=int, default=6)
    parser.add_argument("--vivos", action="store_true", help="mide también los pesos previos al promedio")
    args = parser.parse_args()
    if not 1 <= args.filas <= 500_000 - HOLDOUT_START:
        parser.error("--filas fuera del parquet")
    torch.set_num_threads(args.hilos)
    rows = load_rows(args.datos, HOLDOUT_START + args.filas)[HOLDOUT_START:]
    rows = torch.from_numpy(rows.astype(np.int64))
    languages = pq.read_table(args.datos, columns=["lang"]).column(0)
    languages = np.array(languages.slice(HOLDOUT_START, args.filas).to_pylist())
    weights = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
    print(json.dumps({key: int((languages == key).sum()) for key in weights}))
    control = None
    comparisons = [(run, False) for run in args.runs]
    if args.vivos:
        comparisons.extend((run, True) for run in args.runs)
    for run, live in comparisons:
        loss = evaluate(run, rows, args.corte, live)
        if control is None:
            control = loss
        by_language = {key: loss[languages == key].mean() for key in weights if key in languages}
        result = dict(run=str(run), corte=args.corte, vivos=live, nats=loss.mean(), lenguas=by_language,
                      delta=(loss - control).mean(), filas_mejores=int((loss < control).sum()))
        if len(by_language) == len(weights):
            result["nats_ponderados"] = sum(by_language[k] * w for k, w in weights.items())
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
