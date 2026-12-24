import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr, gamma_ptr, beta_ptr, y_ptr,
    S,  # C*H*W (per image, flattened)
    G,  # num_groups
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)

    Sg = S // G  # elements per (image, group)
    base = x_ptr + n * S
    gbase = g * Sg

    offs = tl.arange(0, BLOCK_SIZE)

    # Pass 1: mean / variance over this (n, g) group
    sum_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    sumsq_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, Sg, BLOCK_SIZE):
        idx = start + offs
        m = idx < Sg
        v = tl.load(base + gbase + idx, mask=m, other=0.0).to(tl.float32)
        sum_val += v
        sumsq_val += v * v
    mean = tl.sum(sum_val) / Sg
    var = tl.sum(sumsq_val) / Sg - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize + affine, write to y
    for start in range(0, Sg, BLOCK_SIZE):
        idx = start + offs
        m = idx < Sg
        v = tl.load(base + gbase + idx, mask=m, other=0.0).to(tl.float32)
        gam = tl.load(gamma_ptr + gbase + idx, mask=m, other=1.0).to(tl.float32)
        bet = tl.load(beta_ptr + gbase + idx, mask=m, other=0.0).to(tl.float32)
        yn = (v - mean) * rstd * gam + bet
        tl.store(y_ptr + n * S + gbase + idx, yn, mask=m)


@triton.jit
def _layernorm_kernel(
    x_ptr, gamma_ptr, beta_ptr, y_ptr,
    S,  # normalized_shape product (per sample)
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    base = x_ptr + n * S
    ybase = y_ptr + n * S

    offs = tl.arange(0, BLOCK_SIZE)

    # Pass 1: mean / variance over the whole sample (loop tiles to cover any S)
    sum_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    sumsq_val = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, S, BLOCK_SIZE):
        idx = start + offs
        m = idx < S
        v = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        sum_val += v
        sumsq_val += v * v
    mean = tl.sum(sum_val) / S
    var = tl.sum(sumsq_val) / S - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    # Pass 2: normalize + affine, write to y
    for start in range(0, S, BLOCK_SIZE):
        idx = start + offs
        m = idx < S
        v = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
        gam = tl.load(gamma_ptr + idx, mask=m, other=1.0).to(tl.float32)
        bet = tl.load(beta_ptr + idx, mask=m, other=0.0).to(tl.float32)
        yn = (v - mean) * rstd * gam + bet
        tl.store(ybase + idx, yn, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.G = num_groups
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        G = self.G
        S = C * H * W            # per-sample flattened size (GroupNorm output)
        S2 = C * H * W           # LayerNorm normalizes over the full per-sample tensor
        x = x.contiguous()
        dev = x.device
        dt = x.dtype

        gbuf = torch.empty((N, S), device=dev, dtype=dt)
        lbuf = torch.empty((N, S2), device=dev, dtype=dt)

        gn_gamma = self.group_norm.weight.contiguous()
        gn_beta = self.group_norm.bias.contiguous()
        ln_gamma = self.layer_norm.weight.contiguous()
        ln_beta = self.layer_norm.bias.contiguous()

        _groupnorm_kernel[(N, G)](
            x, gn_gamma, gn_beta, gbuf, S, G, self.eps, BLOCK_SIZE=128,
        )
        _layernorm_kernel[(N,)](
            gbuf, ln_gamma, ln_beta, lbuf, S2, self.eps, BLOCK_SIZE=128,
        )
        return lbuf.view(N, C, H, W)
