"""Muon for block matrices, AdamW for embeddings and normalization gains."""

import math
from collections import defaultdict

import torch


NS_STEPS = 5


class Muon(torch.optim.Optimizer):
    """Single-device Muon, batched by matrix shape.

    Newton–Schulz coefficients and aspect-ratio scaling follow the original
    Muon algorithm (Keller Jordan et al., https://github.com/KellerJordan/Muon).
    """

    def __init__(self, parameters, lr=0.014, *, normuon=False):
        by_shape = defaultdict(list)
        for name, param in parameters:
            qk = name.endswith((".q_proj.weight", ".k_proj.weight"))
            partitions = 2 if normuon and qk else 1
            by_shape[(tuple(param.shape), partitions)].append(param)
        groups = [dict(params=params, partitions=partitions)
                  for (_, partitions), params in by_shape.items()]
        super().__init__(groups, dict(lr=lr, momentum=0.95, weight_decay=0.02, normuon=normuon))

    def flops_per_step(self):
        cost = 0
        for group in self.param_groups:
            params = group["params"]
            partitions = group["partitions"]
            rows, cols = params[0].shape
            a, b = sorted((rows // partitions, cols))
            cost += len(params) * partitions * 2 * NS_STEPS * a * a * (2 * b + a)
            if group["normuon"]:
                # Conservative allowance for moment reductions and norm restoration.
                cost += len(params) * (16 * rows * cols + 32 * max(rows, cols))
        return cost

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = group["params"]
            rows, cols = params[0].shape
            lr, momentum = group["lr"], group["momentum"]
            buffer = self.state[params[0]]
            gradient = torch.stack([p.grad for p in params])
            if "velocity" not in buffer:
                # Anchor the optimizer state to one parameter without a batch
                # copy on every step. Groups and order are stable on resume.
                buffer["velocity"] = torch.zeros_like(gradient)
            velocity = buffer["velocity"]
            velocity.lerp_(gradient, 1 - momentum)
            update = gradient.lerp_(velocity, momentum)
            partitions = group["partitions"]
            group_rows = rows // partitions
            update = update.reshape(-1, group_rows, cols)
            if group_rows > cols:
                update = update.mT
            update = update / (update.norm(dim=(-2, -1), keepdim=True) + 1e-7)
            if update.is_cuda:
                update = update.to(torch.bfloat16)
            for _ in range(NS_STEPS):
                gram = update @ update.mT
                polynomial = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                update = torch.baddbmm(update, polynomial, update, beta=3.4445)
            if group_rows > cols:
                update = update.mT
            update = update.reshape_as(gradient)
            if group["normuon"]:
                update = normuon_scale(update.float(), gradient, buffer)
            alpha = -lr * max(1.0, math.sqrt(rows / cols))
            for param, direction in zip(params, update.unbind(), strict=True):
                param.mul_(1 - lr * group["weight_decay"]).add_(direction, alpha=alpha)


def normuon_scale(update, gradient, state):
    """Apply NorMuon V4's fourth-root gradient scaling, preserving each matrix norm."""
    columns = update.size(-2) > update.size(-1)
    if columns:
        update, gradient = update.mT, gradient.mT
    moment = gradient.square().mean(dim=-1, keepdim=True)
    if "variance" not in state:
        state["variance"] = torch.zeros_like(moment)
    variance = state["variance"]
    variance.lerp_(moment, 0.05)
    before = update.norm(dim=(-2, -1), keepdim=True)
    floor = variance.mean(dim=-2, keepdim=True) * 1e-4
    update.mul_(variance.maximum(floor).clamp_min_(1e-30).pow_(-0.25))
    update.mul_(before / update.norm(dim=(-2, -1), keepdim=True).clamp_min_(1e-30))
    return update.mT if columns else update


def build_optimizers(model, recipe, fused):
    matrices, embedding, scales, pairs = [], [], [], []
    for name, parameter in model.named_parameters():
        if parameter.ndim < 2:
            scales.append(parameter)
        elif name == "model.embed_tokens.weight":
            embedding.append(parameter)
        elif name.startswith("pairs."):
            pairs.append(parameter)
        else:
            matrices.append((name, parameter))
    if recipe in ("muon", "normuon", "eco"):
        eco = recipe == "eco"
        groups = [
            dict(params=embedding, lr=0.0035 if eco else 0.0025, weight_decay=0.1),
            dict(params=scales, lr=0.008, weight_decay=0.0),
        ]
        if pairs:
            groups.append(dict(params=pairs, lr=0.006, weight_decay=0.0))
        return [
            torch.optim.AdamW(groups, betas=(0.9, 0.96 ** 0.25 if eco else 0.96), fused=fused),
            Muon(matrices, lr=0.010 if eco else 0.014, normuon=recipe == "normuon"),
        ]
    groups = [
        dict(params=[param for _, param in matrices] + embedding,
             lr=6e-4 if recipe == "baseline" else 0.0015, weight_decay=0.1),
        dict(params=scales, lr=6e-4 if recipe == "baseline" else 0.0015, weight_decay=0.0),
    ]
    return [torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=fused)]


def warmup_steps(total, recipe):
    warmup = max(round(total * 0.02), 1)
    return min(warmup, 30) if recipe == "eco" else warmup


def lr_scale(step, total, recipe):
    warmup = warmup_steps(total, recipe)
    if step < warmup:
        return (step + 1) / warmup
    progress = step / max(total - 1, 1)
    if recipe in ("muon", "normuon", "eco"):
        return min(1.0, 0.03 + 0.97 * (1 - progress) / 0.45)
    progress = (step - warmup) / max(total - warmup - 1, 1)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))
