"""Mide la señal marginal de los sufijos sin modificar el control ni guardar pesos."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minigolfo5070.train import Qwen3CopyForCausalLM, get_device, load_rows, loss_on_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path, help="ejecución final-copia-s101 original")
    parser.add_argument("--datos", type=Path, required=True)
    parser.add_argument("--hilos", type=int, default=6)
    parser.add_argument("--dispositivo", choices=("cpu", "directml"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.hilos)
    info = json.loads((args.control / "configuracion.json").read_text(encoding="utf-8"))
    if (info["receta"] != "copia" or info["cortes"].get("3750") != "ck_075"
            or info["lote"] != 100):
        raise ValueError("Se necesita el control de copia con el corte de 375 M")
    rows = load_rows(args.datos, 409_664)
    base = Qwen3CopyForCausalLM.from_pretrained(
        args.control / "ck_075", local_files_only=True, attn_implementation="sdpa"
    )
    base.config.suffix_copy = True
    probe = Qwen3CopyForCausalLM(base.config).eval().requires_grad_(False)
    missing, extra = probe.load_state_dict(base.state_dict(), strict=False)
    if set(missing) != {"suffix_score", "suffix_gate"} or extra:
        raise ValueError("Checkpoint incompatible")
    del base
    device, _ = get_device(args.dispositivo)
    probe.to(device)
    probe.tie_weights()

    def loss(row):
        return loss_on_batch(probe, row.to(device), "final", "sufijo")

    @torch.no_grad()
    def measure(name):
        losses = [loss(row).item() for row in validation.split(1)]
        print(json.dumps(dict(prueba=name, nats=float(np.mean(losses)),
                              puntuacion=probe.suffix_score.cpu().tolist(), puerta=probe.suffix_gate.cpu().tolist(),
                              por_fila=losses)), flush=True)

    # Calibración diagnóstica en las primeras 128 filas, ya vistas por el control.
    # Las 64 filas de medición son posteriores tanto al corte como a la calibración.
    validation = torch.from_numpy(rows[409_600:].astype(np.int64))
    calibration = torch.from_numpy(rows[:128].astype(np.int64))
    del rows
    probe.config.suffix_copy = False
    measure("control")
    probe.config.suffix_copy = True
    measure("inicial")
    coefficients = [probe.suffix_score, probe.suffix_gate]
    for param in coefficients:
        param.requires_grad_()
    optimizer = torch.optim.Adam(coefficients, lr=0.1)
    for step, row in enumerate(calibration.split(1)):
        optimizer.param_groups[0]["lr"] = 0.1 * (1 - step / len(calibration))
        optimizer.zero_grad(set_to_none=True)
        loss(row).backward()
        optimizer.step()
    measure("calibrado")


if __name__ == "__main__":
    main()
