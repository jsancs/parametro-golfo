"""Minigolfo 6ND and extended causal FLOPs under the PR #159 convention.

Adapted from Iznardo, alberti-v3 (CervantesLabs/parametro-golfo PR #159).
"""
from __future__ import annotations

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from modeling_latentmoe import LatentMoEForCausalLM

MINIGOLFO_CAP = 300_000_000_000_000_000


def count_model_params(net: LatentMoEForCausalLM) -> dict[str, int]:
    n_tot = sum(p.numel() for p in net.parameters())
    inactive = 0
    canon_params = 0
    for name, p in net.named_parameters():
        if ".canon_" in name:
            canon_params += p.numel()
    for layer in net.layers:
        if layer.is_moe:
            eff_topk = layer.moe_topk * layer.moe_experts / max(1, layer.moe_experts + layer.moe_null_experts)
            n_inact_exp = layer.moe_experts - eff_topk
            exp_w = layer.expand[0].weight.numel() + layer.reduce[0].weight.numel()
            if layer.expert_splines is not None:
                exp_w += layer.expert_splines[0].numel()
            inactive += int(round(n_inact_exp * exp_w))
    inactive_moe = inactive
    # Sparse lexical hash tables (lex_v4) activate only 1 row per token (0 matmuls, same convention as PR #98/#111)
    if getattr(net, "lex_v4_embs", None) is not None:
        for tbl in net.lex_v4_embs:
            inactive += (tbl.num_embeddings - 1) * tbl.embedding_dim
    return {
        "totales": n_tot,
        "activos": n_tot - inactive,
        "inactivos_moe": inactive_moe,
        "inactivos_lex": inactive - inactive_moe,
        "canon": canon_params,
    }


def audit_flops(
    net: LatentMoEForCausalLM,
    opt,
    batch: int,
    steps: int,
    seq_len: int,
    device: str,
    use_ema: bool = True,
    diag_steps: int = 0,
) -> dict:
    c = net.config
    p_info = count_model_params(net)
    n_tot = p_info["totales"]
    n_act = p_info["activos"]
    tokens = batch * seq_len * steps

    # No optimizer step or router statistics update during the probe.
    # Autograd stays enabled in eval mode. Only the auxiliary balancing
    # reduction changes, and it has no matmuls. Use FP32 even on CUDA to
    # count the same two expert GEMMs per assignment across torch versions.
    if any(p.grad is not None for p in net.parameters()):
        raise ValueError("Run the FLOPs audit before accumulating gradients")
    was_training = net.training
    net.eval()
    try:
        ids = torch.arange(seq_len + 1, device=device)[None] % (c.vocab_size - 2) + 2
        with torch.enable_grad(), torch.autocast(torch.device(device).type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            with FlopCounterMode(display=False) as fc:
                loss, _ = net.objective(ids[:, :-1], ids[:, 1:])
                loss.backward()
    finally:
        net.zero_grad(set_to_none=True)
        net.train(was_training)

    row_flops_math = int(fc.get_total_flops())
    # QK and AV each cost 2*d per entry, times three for fwd+bwd.
    # Remove T*(T-1)/2 entries per head only from SDPA, never the pointer.
    eff_attn_d = c.attn_dim if getattr(c, "attn_dim", 0) > 0 else c.hidden_size
    upper_tri_sdpa = 6 * c.num_hidden_layers * eff_attn_d * seq_len * (seq_len - 1)
    row_flops_causal = row_flops_math - upper_tri_sdpa
    if row_flops_causal <= 0:
        raise RuntimeError("Missing FLOPs from the math backend")

    model_and_attn_flops = row_flops_causal * batch * steps
    canon_flops = 6 * p_info["canon"] * tokens
    opt_flops = int(opt.total_flops(steps))
    ema_flops = (3 * n_tot * steps) if use_ema else 0
    n_lex_idx = c.lex_v4_tables if getattr(c, "lex_v4_tables", 0) > 0 else (2 if c.dual_bigrams else 0)
    idx_flops = 16 * tokens * n_lex_idx
    rosa_mult = (2 if getattr(c, "rosa_mid_canon", False) else 1) if getattr(c, "rosa_layer0", False) else 0
    rosa_flops = rosa_mult * 64 * seq_len * tokens
    # Elementwise pre-W_up RMSNorm (not tracked by FlopCounterMode): ~4r fwd + ~8r bwd = 12r FLOPs/tok/MoE layer
    pre_up_rmsnorm_flops = (
        12 * len(c.moe_layers) * c.moe_latent_dim * tokens
        if (getattr(c, "moe_latent_up_norm", False) and c.moe_latent_dim > 0)
        else 0
    )
    # Periodic 1-row forward-only diagnostic pass on log steps (ceil(row_flops_causal / 3) per diag step)
    attnres_diag_flops = ((row_flops_causal + 2) // 3) * int(diag_steps) if diag_steps > 0 else 0

    flops_extended = model_and_attn_flops + canon_flops + opt_flops + ema_flops + idx_flops + rosa_flops
    flops_extended_with_extras = flops_extended + pre_up_rmsnorm_flops + attnres_diag_flops
    flops_6nd = 6 * n_act * tokens
    flops_reported = max(flops_6nd, flops_extended_with_extras)

    return {
        "parametros": p_info,
        "tokens": tokens,
        "steps": steps,
        "batch": batch,
        "seq_len": seq_len,
        "flops_6nd_active": flops_6nd,
        "flops_extended_causal": flops_extended,
        "flops_extended_with_extras": flops_extended_with_extras,
        "flops_reported": flops_reported,
        "within_minigolfo_cap": flops_reported <= MINIGOLFO_CAP,
        "margin_pct": round(100.0 * (1.0 - flops_reported / MINIGOLFO_CAP), 3),
        "breakdown": {
            "row_flops_math": row_flops_math,
            "row_flops_causal": row_flops_causal,
            "model_and_attn": model_and_attn_flops,
            "canon_6n": canon_flops,
            "rosa_reserve": rosa_flops,
            "optimizer": opt_flops,
            "ema": ema_flops,
            "lexical_indices": idx_flops,
            "pre_up_rmsnorm": pre_up_rmsnorm_flops,
            "attnres_diagnostics": attnres_diag_flops,
            "attnres_diag_steps": int(diag_steps),
        },
    }
