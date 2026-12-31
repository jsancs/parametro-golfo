"""Self-contained Alberti-v3 and LatentMoE causal language models for Minigolfo.

Adapted from Iznardo, alberti-v3 (CervantesLabs/parametro-golfo PR #159).
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput


class LatentMoEConfig(PretrainedConfig):
    model_type = "latentmoe_golfo"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 640,
        num_hidden_layers: int = 16,
        intermediate_size: int = 2560,
        moe_intermediate_size: int = 0,  # if >0, used as total active FFN width on MoE layers
        attn_dim: int = 0,               # if >0, decoupled internal attention Q dim (e.g. 256 when d=320)
        head_dim: int = 64,
        num_kv_heads: int = 5,
        head_bottleneck_dim: int = 0,    # if >0, asymmetric LM head d -> r -> V (saves 6ND AND ext FLOPs!)
        # Attention & residual connections
        xsa: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        unet_skips: bool = True,
        unet_per_channel: bool = False,
        block_attnres: bool = False,
        attnres_blocks: int = 4,
        intra_doc_mask: bool = True,
        canon_conv: bool = True,
        canon_kernel: int = 4,
        # FFN activation: "splinekan" (1-knot) | "splinekan5" (5-knot) | "splinekan7" (7-knot) | "xielu" | "relu2"
        ffn_act: str = "splinekan",
        # Lexical input memory
        lag2: bool = True,
        dual_bigrams: bool = True,
        dual_pair_p1: int = 65521,
        dual_pair_p2: int = 65519,
        pair_dim: int = 64,
        lex_v4_tables: int = 0,       # 0 = off; 6 = Wave 4; 8 = Wave 5; 10 = Wave 6 (+canon-5g + suf4-2g)
        lex_v4_buckets: int = 131072,
        lex_v4_dim: int = 96,
        lex_v4_mid_inject: bool = False,  # Re-gate fetched lex_v4 vectors at layer L//2 (0 extra lookups)
        lex_ple_rank: int = 0,        # if >0, low-rank PLE injected in ALL layers 1..L-1 (Engram-style)
        rosa_layer0: bool = False,    # Causal ROSA reader at layer 0 (0 matmul FLOPs)
        rosa_max_order: int = 3,
        rosa_mid_canon: bool = False, # 2nd-depth canonical+raw ROSA at L//2 injecting contextual h_{j+1}
        # Output pointer & suffix branches
        pointer: int = 64,
        pointer_heads: int = 1,       # 1, 2, or 4 heads (total dim = pointer)
        pointer_multilayer: bool = False,  # 2 final + 1 mid-layer + 1 cross final-Q x mid-K (same T^2 cost!)
        pointer_scale: float = 1.65,
        pointer_null_key: bool = True,
        pointer_dist_buckets: int = 32,
        pointer_freq_bias: bool = True,
        adaptive_suffix_branches: bool = True,
        adaptive_output_v4: bool = False,  # Per-head 1..3g ptr lex bonus + 5th 5-6g+1skip branch + match stats
        suffix_discount_v5: bool = False,  # Exact learned-discount + continuation diversity U_k/C_k & entropy H_k
        suffix_recency_decay: float = 0.0,
        z_loss_weight: float = 1e-4,
        logit_calib: bool = True,
        # Fine-grained MoE
        moe_layers: tuple[int, ...] = (),
        moe_latent_dim: int = 0,
        moe_latent_norm: bool = False,
        moe_latent_up_norm: bool = False,     # Kimi K3 Stable LatentMoE: RMSNorm before latent_up
        moe_latent_stable_init: bool | None = None,  # None preserves legacy behavior (follows moe_latent_up_norm)
        moe_quantile_balance: bool = False,   # Kimi K3 Stable LatentMoE: loss-free quantile router balancing
        situglu_beta1: float = 4.0,
        situglu_beta2: float = 25.0,
        moe_experts: int = 4,
        moe_topk: int = 1,
        moe_num_heads: int = 1,         # Multi-Head LatentMoE (arXiv:2602.04870): H heads of d//H
        moe_null_experts: int = 0,      # AdaMoE Null Experts (arXiv:2406.13233): zero-FLOP slots
        moe_shared: bool = True,
        moe_shared_gate: bool = False,  # Learned 2*sigmoid gate on shared expert
        moe_shared_dim: int = 0,    # explicit shared FFN width (0 -> auto)
        moe_expert_dim: int = 0,    # explicit per-expert FFN width (0 -> auto)
        moe_shared_spline: bool = False,  # share 1 spline coeff table across experts per layer (enables fused grouped_mm!)
        moe_bias_balance: bool = True,
        moe_aux_with_bias: bool = False,
        moe_aux_weight: float = 0.001,
        moe_weighted_balance: bool = False,  # Wave 6: weight MoE router load balancing by metric lang weights from step 0
        # Standard HF fields
        max_position_embeddings: int = 1000,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        use_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.attn_dim = attn_dim
        self.head_dim = head_dim
        self.head_bottleneck_dim = head_bottleneck_dim
        eff_attn_d = attn_dim if attn_dim > 0 else hidden_size
        self.num_attention_heads = eff_attn_d // head_dim
        self.num_key_value_heads = num_kv_heads
        self.num_kv_heads = num_kv_heads
        self.xsa = xsa
        self.gated_attn = gated_attn
        self.value_residual = value_residual
        self.unet_skips = unet_skips
        self.unet_per_channel = unet_per_channel
        self.block_attnres = block_attnres
        self.attnres_blocks = attnres_blocks
        self.intra_doc_mask = intra_doc_mask
        self.canon_conv = canon_conv
        self.canon_kernel = canon_kernel
        self.ffn_act = ffn_act
        self.lag2 = lag2
        self.dual_bigrams = dual_bigrams
        self.dual_pair_p1 = dual_pair_p1
        self.dual_pair_p2 = dual_pair_p2
        self.pair_dim = pair_dim
        self.lex_v4_tables = lex_v4_tables
        self.lex_v4_buckets = lex_v4_buckets
        self.lex_v4_dim = lex_v4_dim
        self.lex_v4_mid_inject = lex_v4_mid_inject
        self.lex_ple_rank = lex_ple_rank
        self.rosa_layer0 = rosa_layer0
        self.rosa_max_order = rosa_max_order
        self.rosa_mid_canon = rosa_mid_canon
        self.pointer = pointer
        self.pointer_heads = pointer_heads
        self.pointer_multilayer = pointer_multilayer
        self.pointer_scale = pointer_scale
        self.pointer_null_key = pointer_null_key
        self.pointer_dist_buckets = pointer_dist_buckets
        self.pointer_freq_bias = pointer_freq_bias
        self.adaptive_suffix_branches = adaptive_suffix_branches
        self.adaptive_output_v4 = adaptive_output_v4
        self.suffix_discount_v5 = suffix_discount_v5
        self.suffix_recency_decay = suffix_recency_decay
        self.z_loss_weight = z_loss_weight
        self.logit_calib = logit_calib
        self.moe_layers = tuple(int(x) for x in moe_layers)
        if not 0 <= moe_latent_dim <= hidden_size or not 1 <= moe_topk <= (moe_experts + moe_null_experts):
            raise ValueError("Invalid latent width or expert count")
        if moe_num_heads < 1 or hidden_size % moe_num_heads != 0 or moe_experts % moe_num_heads != 0:
            raise ValueError("Invalid moe_num_heads")
        if moe_num_heads > 1 and moe_topk % moe_num_heads != 0:
            raise ValueError("moe_topk must be divisible by moe_num_heads")
        self.moe_latent_dim = moe_latent_dim
        self.moe_latent_norm = moe_latent_norm
        self.moe_latent_up_norm = moe_latent_up_norm
        self.moe_latent_stable_init = moe_latent_stable_init
        self.moe_quantile_balance = moe_quantile_balance
        self.situglu_beta1 = situglu_beta1
        self.situglu_beta2 = situglu_beta2
        self.moe_experts = moe_experts
        self.moe_topk = moe_topk
        self.moe_num_heads = moe_num_heads
        self.moe_null_experts = moe_null_experts
        self.moe_shared = moe_shared
        self.moe_shared_gate = moe_shared_gate
        self.moe_shared_dim = moe_shared_dim
        self.moe_expert_dim = moe_expert_dim
        self.moe_shared_spline = moe_shared_spline
        self.moe_bias_balance = moe_bias_balance
        self.moe_aux_with_bias = moe_aux_with_bias
        self.moe_aux_weight = moe_aux_weight
        self.moe_weighted_balance = moe_weighted_balance
        self.max_position_embeddings = max_position_embeddings


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),), eps=1e-6)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = rms_norm(x).chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def apply_spline_kan(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    """C1 quadratic spline per channel:
    - 3 coeffs (1-knot at 0): z * (a + b*relu(z) + c*relu(-z))
    - 7 coeffs (5-knot at 0, +-1.0, +-2.5)
    - 9 coeffs (7-knot at 0, +-0.75, +-1.75, +-3.0)
    Exact ReLU^2 at init ([0, 1, 0, ...]), exact C1 continuity everywhere.
    """
    z = x.float()
    n_c = coeff.size(0)
    if n_c == 3:
        a, b, c = coeff.float().unbind(dim=0)
        return (z * (a + b * z.relu() + c * (-z).relu())).to(x.dtype)
    if n_c == 7:
        a, b, c, d1, d2, e1, e2 = coeff.float().unbind(dim=0)
        zp = z.relu()
        zn = (-z).relu()
        out = a * z + b * zp.square() - c * zn.square()
        out = out + d1 * (z - 1.0).relu().square() + d2 * (z - 2.5).relu().square()
        out = out - e1 * (-z - 1.0).relu().square() - e2 * (-z - 2.5).relu().square()
        return out.to(x.dtype)
    a, b, c, d1, d2, d3, e1, e2, e3 = coeff.float().unbind(dim=0)
    zp = z.relu()
    zn = (-z).relu()
    out = a * z + b * zp.square() - c * zn.square()
    out = (
        out
        + d1 * (z - 0.75).relu().square()
        + d2 * (z - 1.75).relu().square()
        + d3 * (z - 3.0).relu().square()
        - e1 * (-z - 0.75).relu().square()
        - e2 * (-z - 1.75).relu().square()
        - e3 * (-z - 3.0).relu().square()
    )
    return out.to(x.dtype)


def _init_spline_param(h: int, act: str) -> nn.Parameter:
    n_c = 9 if act == "splinekan7" else (7 if act == "splinekan5" else 3)
    init = torch.zeros((n_c, h), dtype=torch.float32)
    init[1] = 1.0  # Exact ReLU^2 at step 0
    return nn.Parameter(init)


class CausalCanonConv(nn.Module):
    """Causal depthwise short-conv (k=4, identity-init) with strict <eos> reset."""

    def __init__(self, d: int, k: int = 4):
        super().__init__()
        self.k = k
        w = torch.zeros(k, d)
        w[0] = 1.0
        self.weight = nn.Parameter(w)

    def forward(self, x: torch.Tensor, doc_id: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        w = self.weight.to(x.dtype)
        out = x * w[0]
        for off in range(1, self.k):
            if off >= t:
                break
            shifted = F.pad(x[:, :-off, :], (0, 0, off, 0))
            same_doc = doc_id[:, off:] == doc_id[:, :-off]
            same_doc = F.pad(same_doc, (off, 0), value=False)
            out = out + (shifted * same_doc.unsqueeze(-1).to(x.dtype)) * w[off]
        return out


class XIELU(nn.Module):
    def __init__(self, alpha_p_init: float = 0.8, alpha_n_init: float = 0.8, beta: float = 0.5):
        super().__init__()
        self.alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_p_init))))
        self.alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(alpha_n_init))))
        self.beta = beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ap = F.softplus(self.alpha_p).to(x.dtype)
        an = F.softplus(self.alpha_n).to(x.dtype)
        pos = ap * x * x + self.beta * x
        neg = an * torch.expm1(x.clamp(min=-10.0, max=0.0)) - an * x + self.beta * x
        return torch.where(x > 0, pos, neg)


def apply_situ_glu(gu: torch.Tensor, beta1: float = 4.0, beta2: float = 25.0) -> torch.Tensor:
    """Kimi K3 SiTU-GLU: bounded smooth GLU preventing BF16 activation spikes."""
    g, u = gu.float().chunk(2, dim=-1)
    gate = (beta1 * torch.tanh(g / beta1)) * torch.sigmoid(g)
    val = beta2 * torch.tanh(u / beta2)
    return (gate * val).to(gu.dtype)


@torch.no_grad()
def _quantile_bias_target(scores_sig: torch.Tensor, alpha_i: torch.Tensor, k: int, n_exp: int) -> torch.Tensor:
    """Kimi K3 Quantile Balancing target bias from batch score margins."""
    n_tok = scores_sig.size(0)
    if n_tok <= 2:
        return scores_sig.new_zeros((n_exp,), dtype=torch.float32)
    q = max(1, min(n_tok - 1, int(round(n_tok * k / n_exp))))
    margins = scores_sig - alpha_i[:, None]  # [N_tok, N_exp]
    # (q + 1)-th largest value == (n_tok - q)-th smallest value (1-indexed for kthvalue)
    kth = max(1, min(n_tok, n_tok - q))
    b_hat = -torch.kthvalue(margins, kth, dim=0).values
    return b_hat - b_hat.mean()


class DenseFFN(nn.Module):
    def __init__(self, d: int, h: int, act: str = "splinekan", beta1: float = 4.0, beta2: float = 25.0):
        super().__init__()
        self.act_name = act
        self.beta1 = beta1
        self.beta2 = beta2
        self.up = nn.Linear(d, (2 * h) if act == "situglu" else h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        if act in ("splinekan", "splinekan5", "splinekan7"):
            self.spline_coeff = _init_spline_param(h, act)
            self.xielu = None
        elif act == "xielu":
            self.spline_coeff = None
            self.xielu = XIELU()
        else:
            self.spline_coeff = None
            self.xielu = None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.up(z)
        if self.act_name == "situglu":
            h = apply_situ_glu(h, self.beta1, self.beta2)
        elif self.spline_coeff is not None:
            h = apply_spline_kan(h, self.spline_coeff)
        elif self.xielu is not None:
            h = self.xielu(h)
        else:
            h = F.relu(h).square()
        return self.down(h)


def _grouped_mm_fn():
    if hasattr(F, "grouped_mm"):
        return F.grouped_mm
    if hasattr(torch, "_grouped_mm"):
        return torch._grouped_mm
    return None


def _grouped_mm_available(x: torch.Tensor) -> bool:
    # Production fast path targets BF16 Hopper / Blackwell training.
    return x.is_cuda and torch.cuda.get_device_capability(x.device)[0] >= 9 and (
        x.dtype == torch.bfloat16 or
        (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
    )


def _moe_dispatch_fallback(
    sorted_x: torch.Tensor,
    load: torch.Tensor,
    d: int,
    expand: nn.ModuleList,
    reduce: nn.ModuleList,
    expert_splines: nn.ParameterList | None,
    shared_spline: nn.Parameter | None = None,
    ffn_act: str = "relu2",
    beta1: float = 4.0,
    beta2: float = 25.0,
) -> torch.Tensor:
    chunks = sorted_x.split(load.tolist())
    outs = []
    for ei, (t_c, up_m, dn_m) in enumerate(zip(chunks, expand, reduce)):
        if t_c.numel() == 0:
            outs.append(t_c.new_empty((0, d)))
        else:
            h_mid = up_m(t_c)
            if ffn_act == "situglu":
                h_mid = apply_situ_glu(h_mid, beta1, beta2)
            elif expert_splines is not None:
                h_mid = apply_spline_kan(h_mid, expert_splines[ei])
            elif shared_spline is not None:
                h_mid = apply_spline_kan(h_mid, shared_spline)
            else:
                h_mid = F.relu(h_mid).square()
            outs.append(dn_m(h_mid))
    return torch.cat(outs, dim=0)


# Keep the dynamic Python split out of compiled graphs.
if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _moe_dispatch_fallback = torch.compiler.disable(_moe_dispatch_fallback)


_COMPILED_SPLINE_KAN = None


def _apply_spline_kan_dynamic(x: torch.Tensor, coeff: torch.Tensor) -> torch.Tensor:
    global _COMPILED_SPLINE_KAN
    if x.is_cuda and hasattr(torch, "compile"):
        if _COMPILED_SPLINE_KAN is None:
            _COMPILED_SPLINE_KAN = torch.compile(apply_spline_kan, dynamic=True)
        return _COMPILED_SPLINE_KAN(x, coeff)
    return apply_spline_kan(x, coeff)


def _grouped_mm_null_safe(
    gmm,
    sorted_x: torch.Tensor,
    load_real: torch.Tensor,
    w_up: torch.Tensor,
    w_dn: torch.Tensor,
    ffn_act: str,
    moe_spline_coeff: nn.Parameter | None,
    beta1: float,
    beta2: float,
) -> torch.Tensor:
    """Zero-FLOP sliced grouped_mm for AdaMoE Null Experts (avoids uninitialized tail memory)."""
    total_rows = sorted_x.size(0)
    n_real = int(load_real.sum().item())
    if n_real == 0:
        return torch.zeros_like(sorted_x)
    offs = load_real.cumsum(0, dtype=torch.int32)
    sx = sorted_x[:n_real].bfloat16()
    h_mid = gmm(sx, w_up.transpose(-1, -2), offs=offs)
    if ffn_act == "situglu":
        h_mid = apply_situ_glu(h_mid, beta1, beta2).bfloat16()
    elif moe_spline_coeff is not None:
        h_mid = _apply_spline_kan_dynamic(h_mid, moe_spline_coeff).bfloat16()
    else:
        h_mid = F.relu(h_mid).square().bfloat16()
    real_y = gmm(h_mid, w_dn.transpose(-1, -2), offs=offs).to(sorted_x.dtype)
    if n_real == total_rows:
        return real_y
    return F.pad(real_y, (0, 0, 0, total_rows - n_real))


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _grouped_mm_null_safe = torch.compiler.disable(_grouped_mm_null_safe)


def _attnres_read(
    blocks: list[torch.Tensor],
    partial: torch.Tensor | None,
    query: torch.Tensor,
    stats_out: list[dict[str, float]] | None = None,
) -> torch.Tensor:
    """Block Attention Residuals (Kimi Team, 2026, arXiv:2603.15031): depth-wise softmax attention."""
    cands = blocks if partial is None else [*blocks, partial]
    if len(cands) == 1:
        return cands[0]
    v = torch.stack(cands, dim=0)  # [N_blk, B, T, d]
    k = rms_norm(v).float()
    logits = (k * query.float()).sum(dim=-1)  # [N_blk, B, T]
    weights_f = logits.softmax(dim=0)
    if stats_out is not None:
        with torch.no_grad():
            n_blk = weights_f.size(0)
            ent = -(weights_f * weights_f.clamp_min(1e-12).log()).sum(dim=0)
            ent_norm = ent / math.log(float(n_blk))
            stats_out.append(
                {
                    "n_blk": float(n_blk),
                    "ent_norm": float(ent_norm.mean().item()),
                    "max_w": float(weights_f.max(dim=0).values.mean().item()),
                    "b0_w": float(weights_f[0].mean().item()),
                    "last_w": float(weights_f[-1].mean().item()),
                }
            )
    return (weights_f.to(v.dtype).unsqueeze(-1) * v).sum(dim=0)


class LatentMoEBlock(nn.Module):
    def __init__(self, c: LatentMoEConfig, layer_idx: int):
        super().__init__()
        d, h = c.hidden_size, c.intermediate_size
        self.d = d
        self.attn_dim = c.attn_dim if c.attn_dim > 0 else d
        self.head_dim = c.head_dim
        self.heads = self.attn_dim // c.head_dim
        self.kv_heads = c.num_kv_heads
        self.kv_dim = self.kv_heads * c.head_dim
        assert self.heads % self.kv_heads == 0

        self.xsa = c.xsa
        self.use_vres = c.value_residual and layer_idx > 0
        self.qkv = nn.Linear(d, self.attn_dim + 2 * self.kv_dim, bias=False)
        self.proj = nn.Linear(self.attn_dim, d, bias=False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.gate = nn.Parameter(torch.zeros(self.heads * self.heads)) if c.gated_attn else None
        if self.use_vres:
            self.v_lambda = nn.Parameter(torch.full((1, self.kv_heads, 1, 1), 0.15))

        self.canon_a = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None
        self.canon_c = CausalCanonConv(d, c.canon_kernel) if c.canon_conv else None

        self.is_moe = layer_idx in set(c.moe_layers)
        self.moe_topk = c.moe_topk
        self.moe_experts = c.moe_experts
        self.moe_num_heads = c.moe_num_heads
        self.moe_null_experts = c.moe_null_experts
        self.moe_total_slots = c.moe_experts + c.moe_null_experts
        self.moe_shared = c.moe_shared
        self.moe_bias_balance = c.moe_bias_balance
        self.moe_quantile_balance = c.moe_quantile_balance
        self.moe_aux_with_bias = c.moe_aux_with_bias
        self.moe_weighted_balance = c.moe_weighted_balance
        self.ffn_act = c.ffn_act
        self.situglu_beta1 = c.situglu_beta1
        self.situglu_beta2 = c.situglu_beta2

        if self.is_moe:
            if c.moe_expert_dim > 0:
                exp_h = c.moe_expert_dim
                sh_h = c.moe_shared_dim if c.moe_shared_dim > 0 else exp_h
            else:
                h_eff = c.moe_intermediate_size if c.moe_intermediate_size > 0 else h
                live = c.moe_topk + (1 if c.moe_shared else 0)
                assert h_eff % live == 0, f"moe width {h_eff} must be divisible by live={live}"
                exp_h = h_eff // live
                sh_h = exp_h
            if c.moe_num_heads > 1:
                assert c.moe_null_experts == 0, "Combine moe_num_heads>1 and null experts separately"
                r = d // c.moe_num_heads
                e_per_h = c.moe_experts // c.moe_num_heads
                self.routed_dim = r
                self.router = None
                self.mh_router = nn.Parameter(torch.empty(c.moe_num_heads, e_per_h, r))
                self.latent_down = None
                self.latent_up = nn.Linear(d, d, bias=False)
                if c.moe_bias_balance or c.moe_quantile_balance:
                    self.register_buffer("router_bias", torch.zeros(c.moe_num_heads, e_per_h))
            else:
                self.mh_router = None
                self.router = nn.Linear(d, self.moe_total_slots, bias=False)
                if c.moe_bias_balance or c.moe_quantile_balance:
                    self.register_buffer("router_bias", torch.zeros(self.moe_total_slots))
                r = c.moe_latent_dim or d
                self.routed_dim = r
                self.latent_down = nn.Linear(d, r, bias=False) if c.moe_latent_dim else None
                self.latent_up = nn.Linear(r, d, bias=False) if c.moe_latent_dim else None
            self.latent_norm = c.moe_latent_norm
            self.latent_up_norm = c.moe_latent_up_norm
            exp_up_h = (2 * exp_h) if c.ffn_act == "situglu" else exp_h
            self.expand = nn.ModuleList(nn.Linear(r, exp_up_h, bias=False) for _ in range(c.moe_experts))
            self.reduce = nn.ModuleList(nn.Linear(exp_h, r, bias=False) for _ in range(c.moe_experts))
            if c.ffn_act in ("splinekan", "splinekan5", "splinekan7"):
                if c.moe_shared_spline:
                    self.expert_splines = None
                    self.moe_spline_coeff = _init_spline_param(exp_h, c.ffn_act)
                else:
                    self.expert_splines = nn.ParameterList(
                        _init_spline_param(exp_h, c.ffn_act) for _ in range(c.moe_experts)
                    )
                    self.moe_spline_coeff = None
            else:
                self.expert_splines = None
                self.moe_spline_coeff = None
            self.shared_ffn = (
                DenseFFN(d, sh_h, c.ffn_act, c.situglu_beta1, c.situglu_beta2) if c.moe_shared else None
            )
            self.shared_gate = nn.Linear(d, 1, bias=False) if (c.moe_shared and c.moe_shared_gate) else None
            self.ffn = None
            self._last_load = None
            self._last_qbias = None
            self._last_qcount = 0
            self._last_real_assign = None
            self._last_real_toks = 0.0
        else:
            self.router = None
            self.mh_router = None
            self.shared_ffn = None
            self.shared_gate = None
            self.expert_splines = None
            self.moe_spline_coeff = None
            self.ffn = DenseFFN(d, h, c.ffn_act, c.situglu_beta1, c.situglu_beta2)
            self._last_load = None
            self._last_qbias = None
            self._last_qcount = 0
            self._last_real_assign = None
            self._last_real_toks = 0.0

    def _attention(
        self,
        z: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ):
        b, t, d = z.shape
        qkv = self.qkv(z)
        q, k, v = qkv.split([self.attn_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        v0_out = v if v0 is None else v0
        if v0 is not None and self.use_vres:
            lam = self.v_lambda.to(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        q = rotate(q, cos, sin) * self.gain.to(q.dtype)
        k = rotate(k, cos, sin)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k_full = k.repeat_interleave(rep, dim=1)
            v_full = v.repeat_interleave(rep, dim=1)
        else:
            k_full, v_full = k, v

        if attn_mask is not None:
            a = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask)
        else:
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)

        if self.xsa:
            u = F.normalize(v_full.float(), dim=-1, eps=1e-6).to(a.dtype)
            a = a - (a * u).sum(-1, keepdim=True) * u

        a = a.transpose(1, 2)
        if self.gate is not None:
            gate = F.linear(z[..., : self.heads], self.gate.view(self.heads, self.heads))
            a = a * (2.0 * gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, self.attn_dim)), v0_out

    def _route_moe_multihead(self, z: torch.Tensor, tok_bal_w: torch.Tensor | None = None):
        """Multi-Head LatentMoE (Cui et al., ICML 2026, arXiv:2602.04870): H independent head-MoEs."""
        x = z.flatten(0, 1)  # [N_tok, d]
        n_tok = x.size(0)
        h_cnt = self.moe_num_heads
        r = self.routed_dim
        e_h = self.moe_experts // h_cnt
        k_h = self.moe_topk // h_cnt

        x_heads = x.view(n_tok, h_cnt, r)  # [N_tok, H, r], zero rank loss!
        scores = torch.einsum("nhr,her->nhe", x_heads.float(), self.mh_router.float())  # [N_tok, H, E_h]
        sel_scores = scores + self.router_bias.unsqueeze(0) if self.moe_bias_balance else scores

        _, top_idx_local = sel_scores.topk(k_h, dim=-1)  # [N_tok, H, k_h]
        raw_top = scores.gather(-1, top_idx_local)
        raw_sig = raw_top.sigmoid()
        top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)  # [N_tok, H, k_h]

        head_offsets = (torch.arange(h_cnt, device=x.device, dtype=top_idx_local.dtype) * e_h).view(1, h_cnt, 1)
        global_idx = top_idx_local + head_offsets  # [N_tok, H, k_h] in [0, E-1]

        flat_idx = global_idx.reshape(-1)  # [N_tok * H * k_h]
        flat_w = top_w.reshape(-1)
        routed_flat = x_heads.reshape(n_tok * h_cnt, r)

        load = torch.bincount(flat_idx, minlength=self.moe_experts)
        order = flat_idx.argsort()
        sorted_x = routed_flat[order // k_h]

        gmm = _grouped_mm_fn()
        if gmm is not None and self.expert_splines is None and _grouped_mm_available(sorted_x):
            offs = load.cumsum(0, dtype=torch.int32)
            sx = sorted_x.bfloat16()
            w_up = torch.stack([m.weight for m in self.expand], dim=0).bfloat16()
            w_dn = torch.stack([m.weight for m in self.reduce], dim=0).bfloat16()
            h_mid = gmm(sx, w_up.transpose(-1, -2), offs=offs)
            if self.ffn_act == "situglu":
                h_mid = apply_situ_glu(h_mid, self.situglu_beta1, self.situglu_beta2).bfloat16()
            elif self.moe_spline_coeff is not None:
                h_mid = apply_spline_kan(h_mid, self.moe_spline_coeff).bfloat16()
            else:
                h_mid = F.relu(h_mid).square().bfloat16()
            sorted_y = gmm(h_mid, w_dn.transpose(-1, -2), offs=offs).to(x.dtype)
        else:
            sorted_y = _moe_dispatch_fallback(
                sorted_x,
                load,
                r,
                self.expand,
                self.reduce,
                self.expert_splines,
                self.moe_spline_coeff,
                self.ffn_act,
                self.situglu_beta1,
                self.situglu_beta2,
            )

        unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
        weighted = unsorted * flat_w[:, None]
        out_heads = weighted.view(n_tok, h_cnt, k_h, r).sum(dim=2)  # [N_tok, H, r]
        out = out_heads.reshape(n_tok, self.d)
        if self.latent_up is not None:
            if self.latent_up_norm:
                out = rms_norm(out)
            out = self.latent_up(out)

        use_wbal = self.moe_weighted_balance and self.training and tok_bal_w is not None
        if use_wbal:
            w_tok = tok_bal_w.float()
            w_flat = w_tok.repeat_interleave(h_cnt * k_h)
            bal_load = torch.bincount(flat_idx, weights=w_flat, minlength=self.moe_experts).float().view(h_cnt, e_h)
        else:
            bal_load = load.float().view(h_cnt, e_h)

        if self.moe_bias_balance and self.training:
            ld = bal_load.detach()
            self._last_load = ld if self._last_load is None else (self._last_load + ld)
        if (not self.moe_bias_balance) or self.moe_aux_with_bias:
            probs = scores.softmax(dim=-1)  # [N_tok, H, E_h]
            if use_wbal:
                w_probs = (probs * w_tok[:, None, None]).sum(0) / w_tok.sum().clamp_min(1e-6)  # [H, E_h]
                frac = e_h * bal_load / bal_load.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                balance = (w_probs * frac).sum(dim=-1).mean()
            else:
                frac = e_h * bal_load / max(1, n_tok * k_h)
                balance = (probs.mean(0) * frac).sum(dim=-1).mean()
        else:
            balance = x.new_zeros((), dtype=torch.float32)
        return out.view_as(z), balance

    def _route_moe(self, z: torch.Tensor, tok_bal_w: torch.Tensor | None = None):
        if self.moe_num_heads > 1:
            return self._route_moe_multihead(z, tok_bal_w=tok_bal_w)
        x = z.flatten(0, 1)
        n_tok = x.size(0)
        n_slots = self.moe_total_slots
        # Eq. 2 of arXiv:2601.18089. Route in d and compress once per token.
        scores = self.router(x).float()
        routed = x
        if self.latent_down is not None:
            routed = self.latent_down(x)
            if self.latent_norm:
                routed = rms_norm(routed)
        k = self.moe_topk
        if self.moe_quantile_balance:
            # Kimi K3 Quantile Balancing: sigmoid scores s_i in (0, 1), select top-(k+1) of s_i + b
            s_sig = scores.sigmoid()
            sel_scores = s_sig + self.router_bias
            kp1 = min(n_slots, k + 1)
            top_vals_p1, top_idx_p1 = sel_scores.topk(kp1, dim=-1)
            top_idx = top_idx_p1[:, :k]
            raw_sig = s_sig.gather(-1, top_idx)
            top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
            flat_idx = top_idx.reshape(-1)
            flat_w = top_w.reshape(-1)
            if self.training and kp1 > k:
                alpha_i = top_vals_p1[:, k].detach()
                qb = _quantile_bias_target(s_sig.detach(), alpha_i, k, n_slots)
                self._last_qbias = qb if self._last_qbias is None else (self._last_qbias + qb)
                self._last_qcount += 1
        else:
            sel_scores = scores + self.router_bias if self.moe_bias_balance else scores
            if k == 1:
                _, idx = sel_scores.max(-1)
                raw_val = scores.gather(-1, idx[:, None]).squeeze(-1)
                flat_idx = idx
                flat_w = (2.0 * raw_val.sigmoid()).to(x.dtype)
            else:
                _, top_idx = sel_scores.topk(k, dim=-1)
                raw_top = scores.gather(-1, top_idx)
                # Sigmoid normalized top-k gating (DeepSeek-V3 / GLM-4-MoE style)
                raw_sig = raw_top.sigmoid()
                top_w = (raw_sig / raw_sig.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(x.dtype)
                flat_idx = top_idx.reshape(-1)
                flat_w = top_w.reshape(-1)

        load_slots = torch.bincount(flat_idx, minlength=n_slots)
        if self.moe_null_experts > 0:
            # AdaMoE Null Experts (arXiv:2406.13233): slots >= moe_experts perform ZERO compute!
            bin_idx = flat_idx.clamp(max=self.moe_experts)
            order = bin_idx.argsort()
            load_real = load_slots[: self.moe_experts]
            sorted_x = routed[order // k]
            if self.training:
                ra = load_real.sum().detach().float()
                self._last_real_assign = ra if self._last_real_assign is None else (self._last_real_assign + ra)
                self._last_real_toks += float(n_tok)
            gmm = _grouped_mm_fn()
            if gmm is not None and self.expert_splines is None and _grouped_mm_available(sorted_x):
                w_up = torch.stack([m.weight for m in self.expand], dim=0).bfloat16()
                w_dn = torch.stack([m.weight for m in self.reduce], dim=0).bfloat16()
                sorted_y = _grouped_mm_null_safe(
                    gmm,
                    sorted_x,
                    load_real,
                    w_up,
                    w_dn,
                    self.ffn_act,
                    self.moe_spline_coeff,
                    self.situglu_beta1,
                    self.situglu_beta2,
                )
            else:
                n_real = int(load_real.sum().item())
                if n_real == 0:
                    sorted_y = torch.zeros_like(sorted_x)
                else:
                    real_y = _moe_dispatch_fallback(
                        sorted_x[:n_real],
                        load_real,
                        self.routed_dim,
                        self.expand,
                        self.reduce,
                        self.expert_splines,
                        self.moe_spline_coeff,
                        self.ffn_act,
                        self.situglu_beta1,
                        self.situglu_beta2,
                    )
                    sorted_y = F.pad(real_y, (0, 0, 0, sorted_x.size(0) - n_real)) if n_real < sorted_x.size(0) else real_y
        else:
            load = load_slots
            order = flat_idx.argsort()
            sorted_x = routed[order // k]

            gmm = _grouped_mm_fn()
            if gmm is not None and self.expert_splines is None and _grouped_mm_available(sorted_x):
                # Column-major expert weights, cumulative int32 row offsets.
                offs = load.cumsum(0, dtype=torch.int32)
                sx = sorted_x.bfloat16()
                w_up = torch.stack([m.weight for m in self.expand], dim=0).bfloat16()  # [E, H or 2H, D]
                w_dn = torch.stack([m.weight for m in self.reduce], dim=0).bfloat16()  # [E, D, H]
                h_mid = gmm(sx, w_up.transpose(-1, -2), offs=offs)
                if self.ffn_act == "situglu":
                    h_mid = apply_situ_glu(h_mid, self.situglu_beta1, self.situglu_beta2).bfloat16()
                elif self.moe_spline_coeff is not None:
                    h_mid = apply_spline_kan(h_mid, self.moe_spline_coeff).bfloat16()
                else:
                    h_mid = F.relu(h_mid).square().bfloat16()
                sorted_y = gmm(h_mid, w_dn.transpose(-1, -2), offs=offs).to(x.dtype)
            else:
                sorted_y = _moe_dispatch_fallback(
                    sorted_x,
                    load,
                    self.routed_dim,
                    self.expand,
                    self.reduce,
                    self.expert_splines,
                    self.moe_spline_coeff,
                    self.ffn_act,
                    self.situglu_beta1,
                    self.situglu_beta2,
                )

        unsorted = torch.empty_like(sorted_y).index_copy_(0, order, sorted_y)
        weighted = unsorted * flat_w[:, None]
        out = weighted.view(n_tok, k, self.routed_dim).sum(dim=1) if k > 1 else weighted
        if self.latent_up is not None:
            if self.latent_up_norm:
                out = rms_norm(out)
            out = self.latent_up(out)

        use_wbal = self.moe_weighted_balance and self.training and tok_bal_w is not None
        if use_wbal:
            w_tok = tok_bal_w.float()
            w_flat = w_tok.repeat_interleave(k) if k > 1 else w_tok
            bal_load = torch.bincount(flat_idx, weights=w_flat, minlength=n_slots).float()
        else:
            bal_load = load_slots.float()

        if self.moe_bias_balance and (not self.moe_quantile_balance) and self.training:
            ld = bal_load.detach()
            self._last_load = ld if self._last_load is None else (self._last_load + ld)
        if ((not self.moe_bias_balance) and (not self.moe_quantile_balance)) or self.moe_aux_with_bias:
            if use_wbal:
                w_probs = (scores.softmax(-1) * w_tok[:, None]).sum(0) / w_tok.sum().clamp_min(1e-6)
                balance = (w_probs * (n_slots * bal_load / bal_load.sum().clamp_min(1e-6))).sum()
            else:
                balance = (
                    scores.softmax(-1).mean(0)
                    * (n_slots * bal_load / max(1, flat_idx.numel()))
                ).sum()
        else:
            balance = x.new_zeros((), dtype=torch.float32)
        return out.view_as(z), balance

    def attn_delta(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
    ):
        z = rms_norm(x)
        if self.canon_a is not None:
            z = self.canon_a(z, doc_id)
        return self._attention(z, cos, sin, v0, attn_mask)

    def moe_delta(
        self,
        x: torch.Tensor,
        doc_id: torch.Tensor,
        tok_bal_w: torch.Tensor | None = None,
    ):
        zn = rms_norm(x)
        if self.canon_c is not None:
            zn = self.canon_c(zn, doc_id)
        if not self.is_moe:
            return self.ffn(zn), x.new_zeros((), dtype=torch.float32)
        if self.shared_ffn is not None:
            out = self.shared_ffn(zn)
            if self.shared_gate is not None:
                out = out * (2.0 * torch.sigmoid(self.shared_gate(zn)))
        else:
            out = 0.0
        extra, bal = self._route_moe(zn, tok_bal_w=tok_bal_w)
        return out + extra, bal

    def forward(
        self,
        x: torch.Tensor,
        start: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
        doc_id: torch.Tensor,
        tok_bal_w: torch.Tensor | None = None,
    ):
        x = x + self.mix.to(x.dtype) * start
        a_out, v0_out = self.attn_delta(x, cos, sin, v0, attn_mask, doc_id)
        x = x + a_out
        m_out, bal = self.moe_delta(x, doc_id, tok_bal_w=tok_bal_w)
        return x + m_out, v0_out, bal


def _build_log_dist_buckets(max_len: int, num_buckets: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.long)
    dist = (pos[:, None] - pos[None, :]).clamp_min(0)
    exact = min(8, num_buckets)
    if num_buckets <= exact:
        return dist.clamp(max=num_buckets - 1)
    log_buckets = num_buckets - exact
    max_d = max(exact + 1, max_len - 1)
    ratio = torch.log(dist.clamp_min(exact).float() / float(exact)) / math.log(float(max_d) / float(exact))
    bucket_far = exact + (ratio * (log_buckets - 1)).long()
    return torch.where(dist < exact, dist, bucket_far.clamp(max=num_buckets - 1))


def _top_primes_below(limit: int, k: int) -> list[int]:
    primes: list[int] = []
    n = max(3, int(limit) - 1)
    if n % 2 == 0:
        n -= 1
    while len(primes) < k and n >= 3:
        is_p = True
        d = 3
        while d * d <= n:
            if n % d == 0:
                is_p = False
                break
            d += 2
        if is_p:
            primes.append(n)
        n -= 2
    while len(primes) < k:
        primes.append(max(2, limit))
    return primes


class LatentMoEForCausalLM(PreTrainedModel):
    config_class = LatentMoEConfig
    _supports_sdpa = True

    def __init__(self, config: LatentMoEConfig):
        super().__init__(config)
        c, d = config, config.hidden_size
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.lag2 = nn.Parameter(torch.zeros(d)) if c.lag2 else None
        self.layers = nn.ModuleList(LatentMoEBlock(c, i) for i in range(c.num_hidden_layers))
        if c.head_bottleneck_dim > 0:
            self.head_down = nn.Linear(d, c.head_bottleneck_dim, bias=False)
            self.head = nn.Linear(c.head_bottleneck_dim, c.vocab_size, bias=False)
        else:
            self.head_down = None
            self.head = nn.Linear(d, c.vocab_size, bias=False)

        assert c.pointer % c.pointer_heads == 0
        self.ptr_heads = c.pointer_heads
        self.ptr_head_dim = c.pointer // c.pointer_heads
        self.pointer = nn.Linear(d, 3 * c.pointer, bias=False)
        if c.pointer_multilayer:
            assert self.ptr_heads == 4, "pointer_multilayer expects pointer_heads=4"
            self.pointer_mid = nn.Linear(d, 3 * (2 * self.ptr_head_dim), bias=False)
        else:
            self.pointer_mid = None
        if self.ptr_heads > 1:
            self.ptr_log_temp = nn.Parameter(torch.zeros(self.ptr_heads))
        else:
            self.ptr_log_temp = None

        # Output branch router:
        # - adaptive_output_v4: [gen, ptr_0..ptr_{H-1}, 1g, 2g, 3g, 4g, 5-6g+1skip] (1+H+5 branches)
        # - suffix_discount_v5 adds 8 exact diversity/entropy stats (14 total) + learned absolute discounts D_1..D_4
        n_suf = 5 if c.adaptive_output_v4 else (4 if c.adaptive_suffix_branches else 1)
        n_branches = 1 + self.ptr_heads + n_suf
        self.gate = nn.Linear(d, n_branches, bias=False)
        if c.adaptive_output_v4:
            n_stats = 14 if c.suffix_discount_v5 else 6
            self.suf_v4_gate = nn.Linear(n_stats, n_branches, bias=False)
            self.ptr_lex_bias_h = nn.Parameter(torch.zeros(self.ptr_heads, 3, dtype=torch.float32))
            self.suf56_log_w = nn.Parameter(torch.tensor([2.0, 4.0, 0.0], dtype=torch.float32))
            if c.suffix_discount_v5:
                self.suf_discount_raw = nn.Parameter(torch.full((4,), -1.0, dtype=torch.float32))
            else:
                self.suf_discount_raw = None
        else:
            self.suf_v4_gate = None
            self.ptr_lex_bias_h = None
            self.suf56_log_w = None
            self.suf_discount_raw = None

        if c.unet_skips:
            if c.unet_per_channel:
                self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2, d))
            else:
                self.unet_scales = nn.Parameter(torch.zeros(c.num_hidden_layers // 2))
        if c.block_attnres:
            self.attnres_q_attn = nn.Parameter(torch.zeros(c.num_hidden_layers, d))
            self.attnres_q_mlp = nn.Parameter(torch.zeros(c.num_hidden_layers, d))
            self.attnres_q_out = nn.Parameter(torch.zeros(d))
        else:
            self.attnres_q_attn = None
            self.attnres_q_mlp = None
            self.attnres_q_out = None

        if c.lex_v4_tables > 0:
            self.lex_v4_mods = _top_primes_below(c.lex_v4_buckets, c.lex_v4_tables)
            self.lex_v4_embs = nn.ModuleList(nn.Embedding(m, c.lex_v4_dim) for m in self.lex_v4_mods)
            self.lex_v4_proj = nn.Linear(c.lex_v4_tables * c.lex_v4_dim, d, bias=False)
            self.lex_v4_gates = nn.Linear(d, c.lex_v4_tables, bias=False)
            if c.lex_v4_mid_inject and c.lex_ple_rank == 0:
                self.lex_v4_mid_proj = nn.Linear(c.lex_v4_tables * c.lex_v4_dim, d, bias=False)
                self.lex_v4_mid_gates = nn.Linear(d, c.lex_v4_tables, bias=False)
            else:
                self.lex_v4_mid_proj = None
                self.lex_v4_mid_gates = None
            if c.lex_ple_rank > 0:
                self.lex_ple_down = nn.Linear(c.lex_v4_tables * c.lex_v4_dim, c.lex_ple_rank, bias=False)
                self.lex_ple_gates = nn.ModuleList(
                    nn.Linear(d, c.lex_ple_rank, bias=False) for _ in range(c.num_hidden_layers - 1)
                )
                self.lex_ple_ups = nn.ModuleList(
                    nn.Linear(c.lex_ple_rank, d, bias=False) for _ in range(c.num_hidden_layers - 1)
                )
            else:
                self.lex_ple_down = None
                self.lex_ple_gates = None
                self.lex_ple_ups = None
            # Deterministic persistent lookup tables populated from tokenizer.json before training
            self.register_buffer("canon_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            self.register_buffer("suffix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            if c.lex_v4_tables >= 8:
                self.register_buffer("prefix_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
            if c.lex_v4_tables >= 10:
                self.register_buffer("suffix4_table", torch.arange(c.vocab_size, dtype=torch.long), persistent=True)
        else:
            self.lex_v4_mods = []
            self.lex_v4_embs = None
            self.lex_v4_proj = None
            self.lex_v4_gates = None
            self.lex_v4_mid_proj = None
            self.lex_v4_mid_gates = None
            self.lex_ple_down = None
            self.lex_ple_gates = None
            self.lex_ple_ups = None

        if c.dual_bigrams and c.lex_v4_tables == 0:
            half_pd = c.pair_dim // 2
            self.pairs_a = nn.Embedding(c.dual_pair_p1, half_pd)
            self.pairs_b = nn.Embedding(c.dual_pair_p2, c.pair_dim - half_pd)
            self.lexproj = nn.Linear(c.pair_dim, d, bias=False)
            self.lexgate_a = nn.Linear(d, 1, bias=False)
            self.lexgate_b = nn.Linear(d, 1, bias=False)

        if c.rosa_layer0:
            # Zero-matmul Layer-0 causal ROSA reader (up to 3g, 4g, or 6g) injected into residual
            self.rosa_scale = nn.Parameter(torch.zeros(d))
            self.rosa_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_scale = None
            self.rosa_gate = None

        if c.rosa_mid_canon:
            # 2nd-depth canonical+raw ROSA at layer L//2 injecting contextual h_{j+1}
            self.rosa_mid_scale = nn.Parameter(torch.zeros(d))
            self.rosa_mid_gate = nn.Linear(d, 1, bias=False)
        else:
            self.rosa_mid_scale = None
            self.rosa_mid_gate = None

        if c.pointer_dist_buckets > 0:
            shape = (self.ptr_heads, c.pointer_dist_buckets) if self.ptr_heads > 1 else (c.pointer_dist_buckets,)
            self.ptr_dist_bias = nn.Parameter(torch.zeros(shape))
        else:
            self.ptr_dist_bias = None

        if c.pointer_freq_bias:
            shape = (self.ptr_heads,) if self.ptr_heads > 1 else ()
            self.ptr_freq_scale = nn.Parameter(torch.zeros(shape))
        else:
            self.ptr_freq_scale = None

        if (c.adaptive_output_v4 or c.adaptive_suffix_branches) and c.suffix_recency_decay > 0.0:
            init_dec = math.log(math.expm1(c.suffix_recency_decay))
            self.suf_recency = nn.Parameter(torch.full((n_suf,), init_dec))
        else:
            self.suf_recency = None

        if c.logit_calib:
            self.calib_a = nn.Parameter(torch.zeros(()))
            self.calib_b = nn.Parameter(torch.zeros(()))

        # Non-persistent buffers so safetensors contains only learned parameters (plus tiny persistent tables/biases)
        max_len = c.max_position_embeddings
        pos = torch.arange(max_len, dtype=torch.float32)
        half = c.head_dim // 2
        phase = pos[:, None] * (10000.0 ** (-torch.arange(half, dtype=torch.float32) / half))
        self.register_buffer("cos", phase.cos()[None, None], persistent=False)
        self.register_buffer("sin", phase.sin()[None, None], persistent=False)
        self.register_buffer("tri", torch.ones(max_len, max_len, dtype=torch.bool).tril(), persistent=False)
        if c.pointer_dist_buckets > 0:
            self.register_buffer(
                "dist_buckets",
                _build_log_dist_buckets(max_len, c.pointer_dist_buckets),
                persistent=False,
            )

        init_b = [0.0] + [-2.0] * self.ptr_heads
        if c.adaptive_output_v4:
            init_b += [-3.2, -2.6, -2.2, -1.8, -1.6]
        elif c.adaptive_suffix_branches:
            init_b += [-3.2, -2.6, -2.2, -1.8]
        else:
            init_b += [-2.0]
        self.register_buffer("router_bias_init", torch.tensor(init_b, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def get_input_embeddings(self):
        return self.tokens

    def set_input_embeddings(self, value):
        self.tokens = value

    def get_output_embeddings(self):
        return self.head

    def reset_parameters(self):
        c = self.config
        res_std = 0.02 / math.sqrt(2 * c.num_hidden_layers)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.normal_(self.head.weight, 0.0, 0.007)
        nn.init.zeros_(self.gate.weight)
        if self.suf_v4_gate is not None:
            nn.init.zeros_(self.suf_v4_gate.weight)
        if self.ptr_lex_bias_h is not None:
            nn.init.zeros_(self.ptr_lex_bias_h)
        nn.init.zeros_(self.lag)
        if self.lag2 is not None:
            nn.init.zeros_(self.lag2)
        if self.lex_v4_embs is not None:
            for tbl in self.lex_v4_embs:
                nn.init.normal_(tbl.weight, 0.0, 0.01)
            nn.init.zeros_(self.lex_v4_gates.weight)
            if self.lex_v4_mid_gates is not None:
                nn.init.zeros_(self.lex_v4_mid_gates.weight)
                nn.init.normal_(self.lex_v4_mid_proj.weight, 0.0, res_std)
            if self.lex_ple_gates is not None:
                for gm, um in zip(self.lex_ple_gates, self.lex_ple_ups):
                    nn.init.zeros_(gm.weight)
                    nn.init.normal_(um.weight, 0.0, res_std)
        elif c.dual_bigrams:
            nn.init.zeros_(self.lexgate_a.weight)
            nn.init.zeros_(self.lexgate_b.weight)
        if self.rosa_scale is not None:
            nn.init.zeros_(self.rosa_scale)
            nn.init.zeros_(self.rosa_gate.weight)
        if self.rosa_mid_scale is not None:
            nn.init.zeros_(self.rosa_mid_scale)
            nn.init.zeros_(self.rosa_mid_gate.weight)
        if self.ptr_dist_bias is not None:
            nn.init.zeros_(self.ptr_dist_bias)
        if self.ptr_freq_scale is not None:
            nn.init.zeros_(self.ptr_freq_scale)
        if self.ptr_log_temp is not None:
            nn.init.zeros_(self.ptr_log_temp)
        if c.logit_calib:
            nn.init.zeros_(self.calib_a)
            nn.init.zeros_(self.calib_b)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, 0.0, res_std)
            if layer.ffn is not None:
                nn.init.normal_(layer.ffn.down.weight, 0.0, res_std)
            if layer.shared_ffn is not None:
                nn.init.normal_(layer.shared_ffn.down.weight, 0.0, res_std)
            if layer.shared_gate is not None:
                nn.init.zeros_(layer.shared_gate.weight)
            if layer.is_moe and layer.mh_router is not None:
                r = layer.routed_dim
                nn.init.normal_(layer.mh_router, mean=0.0, std=0.02)
                nn.init.normal_(layer.latent_up.weight, std=res_std)
                m_exp = layer.reduce[0].in_features
                k_h = layer.moe_topk // layer.moe_num_heads
                gain = math.sqrt(c.hidden_size / r) * (m_exp * k_h / (3 * r)) ** 0.25
                for expand, reduce in zip(layer.expand, layer.reduce):
                    nn.init.normal_(expand.weight, std=0.02 * gain)
                    nn.init.normal_(reduce.weight, std=reduce.in_features ** -0.5)
            elif layer.is_moe and layer.latent_down is not None:
                r = layer.routed_dim
                nn.init.normal_(layer.latent_down.weight, std=c.hidden_size ** -0.5)
                use_stable_init = (
                    layer.latent_up_norm
                    if c.moe_latent_stable_init is None
                    else bool(c.moe_latent_stable_init)
                )
                if use_stable_init:
                    # Input to latent_up is RMS-normalized (unit RMS), so match res_std scale directly
                    nn.init.normal_(layer.latent_up.weight, std=res_std * (2.0 / math.sqrt(r)))
                    for expand, reduce in zip(layer.expand, layer.reduce):
                        nn.init.normal_(expand.weight, std=r ** -0.5)
                        nn.init.normal_(reduce.weight, std=reduce.in_features ** -0.5)
                else:
                    nn.init.normal_(layer.latent_up.weight, std=res_std)
                    # ReLU² starts with E[h²] = 1.5 * Var(preactivation)².
                    # Match the initial routed residual RMS of an iso-width standard MoE
                    # (K_std = K / (d/r), same m) while keeping Eq. 2 strictly linear.
                    m_exp = layer.reduce[0].in_features
                    eff_k = layer.moe_topk * layer.moe_experts / max(1, layer.moe_total_slots)
                    gain = math.sqrt(c.hidden_size / r) * (m_exp * eff_k / (3 * r)) ** 0.25
                    for expand, reduce in zip(layer.expand, layer.reduce):
                        nn.init.normal_(expand.weight, std=0.02 * gain)
                        nn.init.normal_(reduce.weight, std=reduce.in_features ** -0.5)
            elif layer.is_moe:
                for m in layer.reduce:
                    nn.init.normal_(m.weight, 0.0, res_std)
        if self.attnres_q_attn is not None:
            nn.init.zeros_(self.attnres_q_attn)
            nn.init.zeros_(self.attnres_q_mlp)
            nn.init.zeros_(self.attnres_q_out)

    @torch.no_grad()
    def update_router_biases(self, gamma: float = 0.001):
        for layer in self.layers:
            if not layer.is_moe:
                continue
            if layer.moe_quantile_balance:
                if gamma > 0.0 and layer._last_qbias is not None and layer._last_qcount > 0:
                    target = layer._last_qbias / float(layer._last_qcount)
                    eta = min(1.0, 40.0 * gamma)
                    layer.router_bias.lerp_(target, eta)
                layer._last_qbias = None
                layer._last_qcount = 0
                layer._last_load = None
            elif layer.moe_bias_balance:
                if gamma > 0.0 and layer._last_load is not None:
                    load = layer._last_load.float()
                    expected = load.mean(dim=-1, keepdim=True)
                    layer.router_bias.add_(gamma * torch.sign(expected - load))
                layer._last_load = None

    @torch.no_grad()
    def pop_real_expert_stats(self) -> tuple[float, float]:
        tot_assign, tot_toks = 0.0, 0.0
        for layer in self.layers:
            if layer.is_moe and layer.moe_null_experts > 0:
                if layer._last_real_assign is not None:
                    tot_assign += float(layer._last_real_assign.item())
                tot_toks += layer._last_real_toks
                layer._last_real_assign = None
                layer._last_real_toks = 0.0
        return tot_assign, tot_toks

    def _causal_suffix_masks(self, ids: torch.Tensor, allowed: torch.Tensor, extended: bool = False):
        t = ids.size(1)
        strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
        m1 = (ids[:, :, None] == ids[:, None, :]) & strict_prev

        def shift_diag(m: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(m)
            if t > 1:
                out[:, 1:, 1:] = m[:, :-1, :-1]
            return out

        same_prev_doc = strict_prev & shift_diag(allowed)
        m2 = m1 & shift_diag(m1) & same_prev_doc
        m3 = m2 & shift_diag(m2) & same_prev_doc
        m4 = m3 & shift_diag(m3) & same_prev_doc
        cont_toks = F.pad(ids[:, 1:], (0, 1), value=0)
        if not extended:
            return m1, m2, m3, m4, None, None, None, cont_toks
        m5 = m4 & shift_diag(m4) & same_prev_doc
        m6 = m5 & shift_diag(m5) & same_prev_doc
        # 1-skip 2-gram match: ids[t]==ids[j] AND ids[t-2]==ids[j-2] within same document
        same_prev2_doc = same_prev_doc & shift_diag(same_prev_doc)
        m_skip = m1 & shift_diag(shift_diag(m1)) & same_prev2_doc
        return m1, m2, m3, m4, m5, m6, m_skip, cont_toks

    def _rosa_layer0_inject(
        self,
        ids: torch.Tensor,
        x_emb: torch.Tensor,
        m2: torch.Tensor,
        m3: torch.Tensor,
        m4: torch.Tensor | None,
        m5: torch.Tensor | None,
        m6: torch.Tensor | None,
        cont_toks: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-matmul Layer-0 causal ROSA reader (up to 6-gram -> 4-gram -> 3-gram -> 2-gram).

        Selects the MOST RECENT earlier same-doc position j < t matching the longest
        suffix ending at t, and injects the embedding of ids[j+1] (<= t!).
        """
        t = ids.size(1)
        pos_idx = torch.arange(1, t + 1, device=ids.device, dtype=torch.long)[None, None, :]
        stride = t + 2
        if self.config.rosa_max_order >= 6 and m6 is not None and m5 is not None and m4 is not None:
            prio = (
                m6.long() * (4 * stride + pos_idx)
                + m5.long() * (3 * stride + pos_idx)
                + m4.long() * (2 * stride + pos_idx)
                + m3.long() * (stride + pos_idx)
                + m2.long() * pos_idx
            )
        elif self.config.rosa_max_order >= 4 and m4 is not None:
            prio = m4.long() * (2 * stride + pos_idx) + m3.long() * (stride + pos_idx) + m2.long() * pos_idx
        else:
            prio = m3.long() * (stride + pos_idx) + m2.long() * pos_idx
        best_val, best_j = prio.max(dim=-1)  # [B, T]
        has_rosa = (best_val > 0).unsqueeze(-1).to(x_emb.dtype)
        pred_tok = cont_toks.gather(-1, best_j)
        rosa_emb = rms_norm(self.tokens(pred_tok))
        gate = torch.sigmoid(self.rosa_gate(x_emb) - 1.5).to(x_emb.dtype)
        return x_emb + (self.rosa_scale.to(x_emb.dtype) * gate * has_rosa) * rosa_emb

    def _rosa_mid_canon_inject(
        self,
        h: torch.Tensor,
        cid: torch.Tensor,
        allowed: torch.Tensor,
        m3: torch.Tensor,
        m4: torch.Tensor,
    ) -> torch.Tensor:
        """2nd-depth causal canonical+raw ROSA at layer L//2 injecting contextual state h_{j+1}.

        Strictly causal: since j < t in the same doc, j + 1 <= t and h[:, j + 1] is already known.
        """
        t = cid.size(1)
        with torch.no_grad():
            strict_prev = allowed & self.tri[:t, :t].tril(diagonal=-1)
            cm1 = (cid[:, :, None] == cid[:, None, :]) & strict_prev

            def shift_d(m: torch.Tensor) -> torch.Tensor:
                out = torch.zeros_like(m)
                if t > 1:
                    out[:, 1:, 1:] = m[:, :-1, :-1]
                return out

            same_prev_doc = strict_prev & shift_d(allowed)
            cm2 = cm1 & shift_d(cm1) & same_prev_doc
            cm3 = cm2 & shift_d(cm2) & same_prev_doc
            cm4 = cm3 & shift_d(cm3) & same_prev_doc
            pos_idx = torch.arange(1, t + 1, device=cid.device, dtype=torch.long)[None, None, :]
            stride = t + 2
            # Prefer exact raw 4g/3g on ties, otherwise canonical 4g > 3g > 2g, breaking ties by most recent j
            prio = (
                m4.long() * (4 * stride + pos_idx)
                + cm4.long() * (3 * stride + pos_idx)
                + m3.long() * (2 * stride + pos_idx)
                + cm3.long() * (stride + pos_idx)
                + cm2.long() * pos_idx
            )
            best_val, best_j = prio.max(dim=-1)  # [B, T]
            has_mid = (best_val > 0).unsqueeze(-1).to(h.dtype)

        h_cont = F.pad(h[:, 1:, :], (0, 0, 0, 1))  # h_cont[:, j] = h[:, j+1]
        idx_exp = best_j.unsqueeze(-1).expand(-1, -1, h.size(-1))
        gathered = rms_norm(h_cont.gather(1, idx_exp))
        gate = torch.sigmoid(self.rosa_mid_gate(rms_norm(h)) - 2.0).to(h.dtype)
        return h + (self.rosa_mid_scale.to(h.dtype) * gate * has_mid) * gathered

    def _suffix_continuations_per_order(
        self,
        m1: torch.Tensor,
        m2: torch.Tensor,
        m3: torch.Tensor,
        m4: torch.Tensor,
        m5: torch.Tensor | None,
        m6: torch.Tensor | None,
        m_skip: torch.Tensor | None,
        t: int,
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor | None]:
        if self.suf_recency is not None:
            pos = torch.arange(t, device=device, dtype=torch.float32)
            denom_d = float(self.config.max_position_embeddings) if self.config.adaptive_output_v4 else float(max(1, t))
            dist = (pos[:, None] - pos[None, :]).clamp_min(0.0) / denom_d
            decays = F.softplus(self.suf_recency.float())

        div_list: list[torch.Tensor] = []
        ent_list: list[torch.Tensor] = []
        if self.config.suffix_discount_v5 and self.suf_discount_raw is not None:
            discounts = torch.sigmoid(self.suf_discount_raw.float())
            raw_masks = []
            for idx_k, (mk, mk1) in enumerate(((m1, m2), (m2, m3), (m3, m4), (m4, m5))):
                with torch.no_grad():
                    ordinal = 1 + mk1.sum(dim=-1)  # [B, T]
                    first_j = F.pad(ordinal[:, 1:] == 1, (0, 1), value=False)
                    ord_j = F.pad(ordinal[:, 1:], (0, 1), value=1).float()
                    cnt_k = mk.float().sum(dim=-1)
                    uniq_k = (mk & first_j[:, None, :]).float().sum(dim=-1)
                    div_k = uniq_k / cnt_k.clamp_min(1.0)
                    om1 = (ord_j - 1.0).clamp_min(1.0)
                    inc_j = ord_j * torch.log(ord_j.clamp_min(1.0)) - (ord_j - 1.0) * torch.log(om1)
                    sum_clogc = (mk.float() * inc_j[:, None, :]).sum(dim=-1)
                    h_k = (torch.log(cnt_k.clamp_min(1.0)) - sum_clogc / cnt_k.clamp_min(1.0)).clamp_min(0.0)
                    div_list.append(div_k)
                    ent_list.append(h_k)
                # Differentiable learned absolute discount: each distinct continuation discounted by D_k on 1st occurrence
                raw_masks.append(mk.float() * (1.0 - discounts[idx_k] * first_j[:, None, :].float()))
        else:
            raw_masks = [m1.float(), m2.float(), m3.float(), m4.float()]

        if self.config.adaptive_output_v4:
            ow = F.softplus(self.suf56_log_w.float())
            m56 = ow[0] * (m5 & ~m6).float() + ow[1] * m6.float() + ow[2] * (m_skip & ~m3).float()
            raw_masks.append(m56)

        weights_list: list[torch.Tensor] = []
        has_match_list: list[torch.Tensor] = []
        for idx_k, wk in enumerate(raw_masks):
            if self.suf_recency is not None:
                wk = wk * torch.exp(-decays[idx_k] * dist)
            denom = wk.sum(dim=-1, keepdim=True)
            has_k = denom.squeeze(-1) > 0.0
            wk = torch.where(denom > 0.0, wk / denom.clamp_min(1e-12), torch.zeros_like(wk))
            weights_list.append(wk)
            has_match_list.append(has_k)

        v4_feats = None
        if self.config.adaptive_output_v4:
            with torch.no_grad():
                c1 = torch.log1p(m1.float().sum(dim=-1))
                c2 = torch.log1p(m2.float().sum(dim=-1))
                c3 = torch.log1p(m3.float().sum(dim=-1))
                c4 = torch.log1p(m4.float().sum(dim=-1))
                c56 = torch.log1p((m5 | m6 | m_skip).float().sum(dim=-1))
                max_ord = (
                    m1.any(-1).float()
                    + m2.any(-1).float()
                    + m3.any(-1).float()
                    + m4.any(-1).float()
                    + m5.any(-1).float()
                    + m6.any(-1).float()
                ) / 6.0
                feats_seq = [c1, c2, c3, c4, c56, max_ord]
                if self.config.suffix_discount_v5:
                    feats_seq.extend(div_list)
                    feats_seq.extend(ent_list)
                v4_feats = torch.stack(feats_seq, dim=-1)  # [B, T, 6 or 14]
        return weights_list, has_match_list, v4_feats

    def distributions(
        self,
        ids: torch.Tensor,
        aux: bool = False,
        router_row_weights: torch.Tensor | None = None,
        attnres_stats_out: list[dict[str, float]] | None = None,
    ):
        c = self.config
        b, t = ids.shape
        eos = c.eos_token_id
        tok_bal_w = (
            router_row_weights.float().unsqueeze(1).expand(b, t).reshape(-1)
            if (router_row_weights is not None and self.training and c.moe_weighted_balance)
            else None
        )

        doc = (ids == eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]) & self.tri[:t, :t]
        m1, m2, m3, m4, m5, m6, m_skip, cont_toks = self._causal_suffix_masks(
            ids, allowed, extended=c.adaptive_output_v4
        )

        x = rms_norm(self.tokens(ids))
        prev_x = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype) * prev_x * (ids != eos).unsqueeze(-1)
        if self.lag2 is not None and t >= 2:
            prev1_id = F.pad(ids[:, :-1], (1, 0), value=eos)
            prev2_x = F.pad(x[:, :-2], (0, 0, 2, 0))
            valid2 = (ids != eos) & (prev1_id != eos)
            x = x + self.lag2.to(x.dtype) * prev2_x * valid2.unsqueeze(-1)

        lex_raw_parts: list[torch.Tensor] | None = None
        u_ple: torch.Tensor | None = None
        cid_for_rosa: torch.Tensor | None = None
        if self.lex_v4_embs is not None:
            prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            prev2 = F.pad(prev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            cid = self.canon_table[ids]
            cid_for_rosa = cid
            cprev1 = F.pad(cid[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            cprev2 = F.pad(cprev1[:, :-1], (1, 0), value=eos).masked_fill((ids == eos) | (prev1 == eos), eos)
            cprev3 = F.pad(cprev2[:, :-1], (1, 0), value=eos).masked_fill(
                (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
            )
            suf_id = self.suffix_table[ids]
            mods = self.lex_v4_mods
            all_idxs = [
                (prev1 * 40503 + ids) % mods[0],                                              # 0: raw bigram
                (cid * 32771 + cprev1) % mods[1],                                             # 1: canon bigram
                (cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(2, len(mods) - 1)],        # 2: canon trigram
                (cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(3, len(mods) - 1)],  # 3: canon 4-gram
                (cprev2 * 92821 + cid) % mods[min(4, len(mods) - 1)],                         # 4: canon skip-bigram (t-2, t)
                (cprev1 * 65599 + suf_id) % mods[min(5, len(mods) - 1)],                      # 5: morph suffix bigram
            ]
            if c.lex_v4_tables >= 7:
                all_idxs.append((prev2 * 104729 + prev1 * 40503 + ids) % mods[min(6, len(mods) - 1)])  # 6: raw trigram
            if c.lex_v4_tables >= 8:
                pref_id = self.prefix_table[ids]
                all_idxs.append((cprev1 * 92821 + pref_id * 31337 + suf_id) % mods[min(7, len(mods) - 1)])  # 7: morph pref+suf
            if c.lex_v4_tables >= 9:
                prev3 = F.pad(prev2[:, :-1], (1, 0), value=eos).masked_fill(
                    (ids == eos) | (prev1 == eos) | (prev2 == eos), eos
                )
                cprev4 = F.pad(cprev3[:, :-1], (1, 0), value=eos).masked_fill(
                    (ids == eos) | (prev1 == eos) | (prev2 == eos) | (prev3 == eos), eos
                )
                all_idxs.append(
                    (cprev4 * 262139 + cprev3 * 131071 + cprev2 * 68917 + cprev1 * 31337 + cid) % mods[min(8, len(mods) - 1)]
                )  # 8: canon 5-gram
            if c.lex_v4_tables >= 10:
                suf4_id = self.suffix4_table[ids]
                suf4_prev1 = F.pad(suf4_id[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
                all_idxs.append((suf4_prev1 * 65599 + suf4_id) % mods[min(9, len(mods) - 1)])  # 9: morph 4-char suffix bigram
            lex_raw_parts = [rms_norm(tbl(ix)) for tbl, ix in zip(self.lex_v4_embs, all_idxs[: c.lex_v4_tables])]
            g_lex = torch.sigmoid(self.lex_v4_gates(x) - 1.5)  # [B, T, K]
            gated = [p_k * g_lex[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
            x = x + self.lex_v4_proj(torch.cat(gated, dim=-1))
            if self.lex_ple_down is not None:
                u_ple = rms_norm(self.lex_ple_down(torch.cat(lex_raw_parts, dim=-1)))
        elif c.dual_bigrams:
            prev1 = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids == eos, eos)
            u_idx = (65599 * ids + prev1) % c.dual_pair_p1
            v_idx = (32771 * prev1 + ids) % c.dual_pair_p2
            ea = rms_norm(self.pairs_a(u_idx)) * torch.sigmoid(self.lexgate_a(x) - 1.5)
            eb = rms_norm(self.pairs_b(v_idx)) * torch.sigmoid(self.lexgate_b(x) - 1.5)
            x = x + self.lexproj(torch.cat((ea, eb), dim=-1))

        if self.rosa_scale is not None:
            x = self._rosa_layer0_inject(ids, x, m2, m3, m4, m5, m6, cont_toks)

        start = x
        attn_mask = allowed.unsqueeze(1) if c.intra_doc_mask else None
        cos = self.cos[:, :, :t].to(x.dtype)
        sin = self.sin[:, :, :t].to(x.dtype)

        h = x
        v0 = None
        balance = x.new_zeros((), dtype=torch.float32)
        n_moe = 0
        half_l = c.num_hidden_layers // 2
        enc_skips: list[torch.Tensor] = []
        x_mid: torch.Tensor | None = None

        if c.block_attnres:
            blocks: list[torch.Tensor] = [start]
            partial: torch.Tensor | None = None
            blk_sz = max(1, c.num_hidden_layers // max(1, c.attnres_blocks))
            for idx_l, layer in enumerate(self.layers):
                h_in = _attnres_read(blocks, partial, self.attnres_q_attn[idx_l], stats_out=attnres_stats_out)
                if idx_l >= 1 and u_ple is not None and self.lex_ple_gates is not None:
                    g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h_in)) - 2.0)
                    ple_d = self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
                    h_in = h_in + ple_d
                    partial = ple_d if partial is None else (partial + ple_d)
                if self.lex_v4_mid_proj is not None and lex_raw_parts is not None and idx_l == half_l:
                    g_mid = torch.sigmoid(self.lex_v4_mid_gates(rms_norm(h_in)) - 2.0)
                    mid_gated = [p_k * g_mid[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
                    mid_d = self.lex_v4_mid_proj(torch.cat(mid_gated, dim=-1))
                    h_in = h_in + mid_d
                    partial = mid_d if partial is None else (partial + mid_d)
                if idx_l == half_l:
                    if self.rosa_mid_scale is not None and cid_for_rosa is not None:
                        h_rosa = self._rosa_mid_canon_inject(h_in, cid_for_rosa, allowed, m3, m4)
                        rosa_d = h_rosa - h_in
                        h_in = h_rosa
                        partial = rosa_d if partial is None else (partial + rosa_d)
                    if self.pointer_mid is not None:
                        x_mid = rms_norm(h_in)

                a_out, v0 = layer.attn_delta(h_in + layer.mix.to(h_in.dtype) * start, cos, sin, v0, attn_mask, doc)
                partial = a_out if partial is None else (partial + a_out)

                h_mlp_in = _attnres_read(blocks, partial, self.attnres_q_mlp[idx_l], stats_out=attnres_stats_out)
                m_out, bl = layer.moe_delta(h_mlp_in, doc, tok_bal_w=tok_bal_w)
                partial = partial + m_out
                if layer.is_moe:
                    balance = balance + bl
                    n_moe += 1
                if (idx_l + 1) % blk_sz == 0 and (idx_l + 1) < c.num_hidden_layers:
                    blocks.append(partial)
                    partial = None
            h = _attnres_read(blocks, partial, self.attnres_q_out, stats_out=attnres_stats_out)
        else:
            for idx_l, layer in enumerate(self.layers):
                if idx_l >= 1 and u_ple is not None and self.lex_ple_gates is not None:
                    g_ple = torch.sigmoid(self.lex_ple_gates[idx_l - 1](rms_norm(h)) - 2.0)
                    h = h + self.lex_ple_ups[idx_l - 1](u_ple * g_ple)
                if self.lex_v4_mid_proj is not None and lex_raw_parts is not None and idx_l == half_l:
                    g_mid = torch.sigmoid(self.lex_v4_mid_gates(rms_norm(h)) - 2.0)
                    mid_gated = [p_k * g_mid[..., k : k + 1] for k, p_k in enumerate(lex_raw_parts)]
                    h = h + self.lex_v4_mid_proj(torch.cat(mid_gated, dim=-1))
                if idx_l == half_l:
                    if self.rosa_mid_scale is not None and cid_for_rosa is not None:
                        h = self._rosa_mid_canon_inject(h, cid_for_rosa, allowed, m3, m4)
                    if self.pointer_mid is not None:
                        x_mid = rms_norm(h)
                if c.unet_skips and idx_l >= c.num_hidden_layers - half_l:
                    skip_idx = c.num_hidden_layers - 1 - idx_l
                    h = h + self.unet_scales[skip_idx].to(h.dtype) * enc_skips[skip_idx]
                h, v0, bl = layer(h, start, cos, sin, v0, attn_mask, doc, tok_bal_w=tok_bal_w)
                if c.unet_skips and idx_l < half_l:
                    enc_skips.append(h)
                if layer.is_moe:
                    balance = balance + bl
                    n_moe += 1

        x = rms_norm(h)

        # Neural copy pointer (1, 2, or 4 heads — optionally multi-layer, strictly causal, reset across <eos>)
        pq, pbefore, pcurr = self.pointer(x).chunk(3, -1)
        non_eos = (ids != eos).unsqueeze(-1).to(pcurr.dtype)
        pkey = pcurr + F.pad(pbefore[:, :-1], (0, 0, 1, 0)) * non_eos

        tok_freq = None
        if self.ptr_freq_scale is not None:
            same_tok_causal = (ids[:, :, None] == ids[:, None, :]) & allowed
            tok_freq = torch.log1p(same_tok_causal.sum(dim=-1).float())  # [B, T]

        copy_list: list[torch.Tensor] = []
        null_list: list[torch.Tensor | None] = []
        if self.ptr_heads == 1:
            score = (rms_norm(pq) @ rms_norm(pkey).mT).float() * (c.pointer_scale / math.sqrt(c.pointer))
            if self.ptr_dist_bias is not None:
                score = score + self.ptr_dist_bias[self.dist_buckets[:t, :t]].float().unsqueeze(0)
            if tok_freq is not None:
                score = score + self.ptr_freq_scale.float() * tok_freq.unsqueeze(1)
            score = score.masked_fill(~allowed, float("-inf"))
            if c.pointer_null_key:
                null_col = torch.zeros((b, t, 1), device=score.device, dtype=torch.float32)
                full_copy = torch.cat([score, null_col], dim=-1).softmax(-1)
                copy_list.append(full_copy[..., :-1])
                null_list.append(full_copy[..., -1])
            else:
                copy_list.append(score.softmax(-1))
                null_list.append(None)
        else:
            pq_h = pq.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)      # [B, H, T, Dh]
            pk_h = pkey.view(b, t, self.ptr_heads, self.ptr_head_dim).transpose(1, 2)    # [B, H, T, Dh]
            if self.pointer_mid is not None and x_mid is not None:
                # Head 0,1: final Q x final K | Head 2: mid Q x mid K | Head 3: final Q x mid K
                pq_m, pb_m, pc_m = self.pointer_mid(x_mid).chunk(3, -1)
                pk_m = pc_m + F.pad(pb_m[:, :-1], (0, 0, 1, 0)) * non_eos
                pq_mh = pq_m.view(b, t, 2, self.ptr_head_dim).transpose(1, 2)
                pk_mh = pk_m.view(b, t, 2, self.ptr_head_dim).transpose(1, 2)
                pq_h = torch.cat((pq_h[:, 0:2], pq_mh[:, 0:1], pq_h[:, 3:4]), dim=1)
                pk_h = torch.cat((pk_h[:, 0:2], pk_mh[:, 0:1], pk_mh[:, 1:2]), dim=1)
            temps = (c.pointer_scale / math.sqrt(self.ptr_head_dim)) * torch.exp(
                self.ptr_log_temp.float().clamp(-2.0, 2.0)
            )
            scores_h = (rms_norm(pq_h) @ rms_norm(pk_h).mT).float() * temps[None, :, None, None]
            if self.ptr_dist_bias is not None:
                scores_h = scores_h + self.ptr_dist_bias[:, self.dist_buckets[:t, :t]].float().unsqueeze(0)
            if tok_freq is not None:
                scores_h = scores_h + self.ptr_freq_scale.float()[None, :, None, None] * tok_freq[:, None, None, :]
            if self.ptr_lex_bias_h is not None:
                # Per-head 1..3-gram causal continuation bonus directly on pointer logits (strictly causal j <= t!)
                m1_s = F.pad(m1[:, :, :-1], (1, 0), value=False) & allowed
                m2_s = F.pad(m2[:, :, :-1], (1, 0), value=False) & allowed
                m3_s = F.pad(m3[:, :, :-1], (1, 0), value=False) & allowed
                lb = self.ptr_lex_bias_h.float()
                scores_h = (
                    scores_h
                    + lb[:, 0][None, :, None, None] * m1_s[:, None].float()
                    + lb[:, 1][None, :, None, None] * m2_s[:, None].float()
                    + lb[:, 2][None, :, None, None] * m3_s[:, None].float()
                )
            scores_h = scores_h.masked_fill(~allowed.unsqueeze(1), float("-inf"))
            for hi in range(self.ptr_heads):
                sc = scores_h[:, hi]
                if c.pointer_null_key:
                    null_col = torch.zeros((b, t, 1), device=sc.device, dtype=torch.float32)
                    fc = torch.cat([sc, null_col], dim=-1).softmax(-1)
                    copy_list.append(fc[..., :-1])
                    null_list.append(fc[..., -1])
                else:
                    copy_list.append(sc.softmax(-1))
                    null_list.append(None)

        logits = self.head(rms_norm(self.head_down(x))).float() if self.head_down is not None else self.head(x).float()
        if c.logit_calib:
            logits = logits + F.logsigmoid(self.calib_a * logits + self.calib_b)

        r_logits = self.gate(x).float() + self.router_bias_init
        no_mask = torch.zeros((b, t), device=ids.device, dtype=torch.bool)

        if c.adaptive_output_v4 or c.adaptive_suffix_branches:
            w_list, has_list, v4_feats = self._suffix_continuations_per_order(
                m1, m2, m3, m4, m5, m6, m_skip, t, ids.device
            )
            if v4_feats is not None and self.suf_v4_gate is not None:
                r_logits = r_logits + self.suf_v4_gate(v4_feats.to(self.suf_v4_gate.weight.dtype)).float()
            branch_mask = torch.stack([no_mask] * (1 + self.ptr_heads) + [~hk for hk in has_list], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)
            suffix_pkg = (w_list, cont_toks)
        else:
            w = m1.float() + 7.0 * m2.float() + 56.0 * m3.float() + 448.0 * m4.float()
            denom = w.sum(dim=-1, keepdim=True)
            has_match = denom.squeeze(-1) > 0.0
            cont_w = torch.where(denom > 0.0, w / denom.clamp_min(1e-12), torch.zeros_like(w))
            branch_mask = torch.stack([no_mask] * (1 + self.ptr_heads) + [~has_match], dim=-1)
            r_logits = r_logits.masked_fill(branch_mask, float("-inf"))
            mix_probs = r_logits.softmax(dim=-1)
            suffix_pkg = ([cont_w], cont_toks)

        if aux:
            return logits, copy_list, mix_probs, null_list, suffix_pkg, balance / max(1, n_moe)
        return logits, copy_list, mix_probs, null_list, suffix_pkg

    def objective(
        self,
        ids: torch.Tensor,
        y: torch.Tensor,
        row_weights: torch.Tensor | None = None,
        global_rw_norm: bool = False,
        z_loss_scale: float | torch.Tensor = 1.0,
        router_row_weights: torch.Tensor | None = None,
    ):
        logits, copy_list, mix_probs, null_list, suffix_pkg, balance = self.distributions(
            ids, aux=True, router_row_weights=router_row_weights
        )
        w_list, cont_toks = suffix_pkg
        log_z = logits.logsumexp(-1)
        ce = log_z - logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)

        id_eq = ids[:, None, :] == y[:, :, None]
        cont_eq = cont_toks[:, None, :] == y[:, :, None]

        w_gen = mix_probs[..., 0]
        p_non_gen = torch.zeros_like(w_gen)
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm
            p_non_gen = p_non_gen + w_h * (cpy * id_eq).sum(-1)

        suf_off = 1 + self.ptr_heads
        for idx_k, wk in enumerate(w_list):
            p_non_gen = p_non_gen + mix_probs[..., suf_off + idx_k] * (wk * cont_eq).sum(-1)

        log_p_gen = w_gen.clamp_min(1e-30).log() - ce
        log_p_cpy = p_non_gen.clamp_min(1e-30).log()
        tok_nll = -torch.logaddexp(log_p_gen, log_p_cpy)

        if row_weights is not None:
            rw = row_weights.float()
            if global_rw_norm:
                main_loss = (tok_nll.mean(dim=-1) * rw).mean()
            else:
                main_loss = (tok_nll.mean(dim=-1) * rw).sum() / rw.sum().clamp_min(1e-12)
        else:
            main_loss = tok_nll.mean()

        loss = main_loss
        if (
            self.config.moe_layers
            and (self.config.moe_aux_with_bias or not self.config.moe_bias_balance)
            and self.config.moe_aux_weight > 0.0
        ):
            loss = loss + self.config.moe_aux_weight * balance
        if self.config.z_loss_weight > 0.0:
            loss = loss + (self.config.z_loss_weight * z_loss_scale) * log_z.square().mean()
        return loss, tok_nll.detach()

    @torch.no_grad()
    def collect_attnres_diagnostics(self, ids: torch.Tensor) -> dict[str, object] | None:
        """Low-overhead diagnostic pass (eval/no_grad on 1-row slice) measuring depth-mixing weights & entropy."""
        if not self.config.block_attnres:
            return None
        was_training = self.training
        self.eval()
        stats_list: list[dict[str, float]] = []
        try:
            self.distributions(ids, aux=False, attnres_stats_out=stats_list)
        finally:
            self.train(was_training)
        if not stats_list:
            return None
        ents = [s["ent_norm"] for s in stats_list]
        max_ws = [s["max_w"] for s in stats_list]
        b0_ws = [s["b0_w"] for s in stats_list]
        last_ws = [s["last_w"] for s in stats_list]
        return {
            "n_reads": len(stats_list),
            "mix_ent_norm_mean": round(sum(ents) / len(ents), 4),
            "mix_ent_norm_min": round(min(ents), 4),
            "mix_max_w_mean": round(sum(max_ws) / len(max_ws), 4),
            "mix_max_w_max": round(max(max_ws), 4),
            "mix_b0_w_mean": round(sum(b0_ws) / len(b0_ws), 4),
            "mix_last_w_mean": round(sum(last_ws) / len(last_ws), 4),
            "layer_ent_norm": [round(e, 3) for e in ents],
        }

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **_):
        logits, copy_list, mix_probs, null_list, suffix_pkg = self.distributions(input_ids, aux=False)
        w_list, cont_toks = suffix_pkg
        t = input_ids.size(1)

        w_gen = mix_probs[..., 0:1]
        cpy_w_total = None
        for hi, (cpy, nm) in enumerate(zip(copy_list, null_list)):
            w_h = mix_probs[..., 1 + hi : 2 + hi]
            if nm is not None:
                w_gen = w_gen + w_h * nm.unsqueeze(-1)
            term = w_h * cpy
            cpy_w_total = term if cpy_w_total is None else (cpy_w_total + term)

        probs = w_gen * logits.softmax(-1)
        probs.scatter_add_(-1, input_ids.unsqueeze(1).expand(-1, t, -1), cpy_w_total)

        suf_off = 1 + self.ptr_heads
        suf_w_total = mix_probs[..., suf_off : suf_off + 1] * w_list[0]
        for idx_k in range(1, len(w_list)):
            suf_w_total = suf_w_total + mix_probs[..., suf_off + idx_k : suf_off + idx_k + 1] * w_list[idx_k]
        probs.scatter_add_(-1, cont_toks.unsqueeze(1).expand(-1, t, -1), suf_w_total)

        logprobs = probs.clamp_min(1e-30).log()
        loss = None
        if labels is not None:
            loss = F.nll_loss(
                logprobs[:, :-1].reshape(-1, logprobs.size(-1)),
                labels[:, 1:].reshape(-1),
            )
        return CausalLMOutput(loss=loss, logits=logprobs)


LatentMoEConfig.register_for_auto_class()
LatentMoEForCausalLM.register_for_auto_class("AutoModelForCausalLM")


# Full-scale presets (~559M-605M tot, ~92M-96M act, ~2.94-2.98e17 FLOPs) and
# compact H200 <=45min presets (~179M-183M tot, ~49M-52M act, ~1.6-1.7e17 FLOPs).
# Tuple: (latent, experts, topk, exp_width, shared_width, hidden, layers, attn_dim, kv_heads, lex_buckets, lex_dim, ple_rank)
PRESETS = {
    "alberti_v3":      (0,   32,  3, 384, 1024, 640, 18, 512, 4, 262144, 96, 48),
    "latentmoe_a4":    (160, 128, 12, 384, 1024, 640, 18, 512, 4, 262144, 96, 48),
    "latentmoe_a25":   (256, 80,  8, 336,  960, 640, 18, 512, 4, 262144, 96, 48),
    "latentmoe_a2":    (320, 64,  6, 320,  960, 640, 18, 512, 4, 262144, 96, 48),
    "alberti_mini":          (0,   32,  3, 256,  768, 512, 12, 512, 4,  65536, 64, 32),
    "latentmoe_a4_mini":     (128, 128, 12, 256, 768, 512, 12, 512, 4,  65536, 64, 32),
    # Kimi K3 Stable LatentMoE (iso-size/iso-FLOP twin of latentmoe_a4_mini):
    # Pre-W_up RMSNorm + SiTU-GLU (beta1=4, beta2=25; 3x176 ≈ 2x256, shared 3x512 == 2x768) + Quantile Balancing (aux-loss-free)
    "stable_latentmoe_a4_mini": (128, 128, 12, 176, 512, 512, 12, 512, 4, 65536, 64, 32),
    # 3 single-variable ablations on top of latentmoe_a4_mini (all ~1.46-1.50e17 FLOPs <= 3e17):
    # Exp 1: Multi-Head LatentMoE (arXiv:2602.04870) — 4 heads of 128 (full rank 512), 4x32 experts, top-3/head = top-12
    "latentmoe_mh4_mini":       (128, 128, 12, 256, 768, 512, 12, 512, 4, 65536, 64, 32),
    # Exp 2: Null Experts / AdaMoE (arXiv:2406.13233) — 128 real + 32 null (0 FLOP), top-15 => exact 12.0 real/tok mean
    "latentmoe_null_mini":      (128, 128, 15, 256, 768, 512, 12, 512, 4, 65536, 64, 32),
    # Exp 3: Block Attention Residuals (arXiv:2603.15031) — 4 blocks of 3 layers replacing static unet_skips
    "latentmoe_attnres_mini":        (128, 128, 12, 256, 768, 512, 12, 512, 4, 65536, 64, 32),
    # Exp 3B: Block AttnRes + ONLY pre-W_up RMSNorm (preserving SplineKAN-7, m=256, sh=768, weighted balance & LR)
    "latentmoe_attnres_upnorm_mini": (128, 128, 12, 256, 768, 512, 12, 512, 4, 65536, 64, 32),
}


def make_preset_config(name: str, *, moe_latent_norm: bool = False) -> LatentMoEConfig:
    (
        latent, experts, topk, width, shared,
        hidden, layers, attn_dim, kv_heads, lex_buckets, lex_dim, ple_rank,
    ) = PRESETS[name]
    is_stable = name.startswith("stable_")
    is_mh4 = name == "latentmoe_mh4_mini"
    is_null = name == "latentmoe_null_mini"
    is_attnres = name in ("latentmoe_attnres_mini", "latentmoe_attnres_upnorm_mini")
    use_up_norm = is_stable or (name == "latentmoe_attnres_upnorm_mini")
    return LatentMoEConfig(
        hidden_size=hidden,
        num_hidden_layers=layers,
        intermediate_size=shared + (12 if is_null else topk) * width,
        attn_dim=attn_dim,
        head_dim=64,
        num_kv_heads=kv_heads,
        head_bottleneck_dim=0,
        unet_skips=not is_attnres,
        unet_per_channel=not is_attnres,
        block_attnres=is_attnres,
        attnres_blocks=4,
        canon_kernel=8,
        ffn_act=("situglu" if is_stable else "splinekan7"),
        dual_bigrams=False,
        lex_v4_tables=10,
        lex_v4_buckets=lex_buckets,
        lex_v4_dim=lex_dim,
        lex_v4_mid_inject=False,
        lex_ple_rank=ple_rank,
        rosa_layer0=True,
        rosa_max_order=6,
        rosa_mid_canon=True,
        pointer=128,
        pointer_heads=4,
        pointer_multilayer=True,
        pointer_dist_buckets=32,
        pointer_freq_bias=True,
        adaptive_suffix_branches=True,
        adaptive_output_v4=True,
        suffix_discount_v5=True,
        suffix_recency_decay=0.5,
        moe_layers=tuple(range(layers)),
        moe_latent_dim=latent,
        moe_latent_norm=moe_latent_norm,
        moe_latent_up_norm=use_up_norm,
        moe_latent_stable_init=is_stable,
        moe_quantile_balance=is_stable,
        moe_experts=experts,
        moe_topk=topk,
        moe_num_heads=(4 if is_mh4 else 1),
        moe_null_experts=(32 if is_null else 0),
        moe_shared=True,
        moe_shared_gate=True,
        moe_shared_dim=shared,
        moe_expert_dim=width,
        moe_shared_spline=not is_stable,
        moe_bias_balance=not is_stable,
        moe_aux_with_bias=not is_stable,
        moe_aux_weight=(0.0 if is_stable else 0.005),
        moe_weighted_balance=not is_stable,
    )
