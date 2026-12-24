import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr, gamma_ptr, beta_ptr, y_ptr,
    C, H, W,
    G,  # num_groups
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)

    Cg = C // G
    g = c // Cg
    gc = c % Cg
    Sg = Cg * H * W

    base = x_ptr + n * (C * H * W)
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

    # Pass 2: normalize + affine (gamma/beta indexed by gc within group), write to y
    for start in range(0, Sg, BLOCK_SIZE):
        idx = start + offs
        m = idx < Sg
        v = tl.load(base + gbase + idx, mask=m, other=0.0).to(tl.float32)
        gam = tl.load(gamma_ptr + gc * (H * W) + idx, mask=m, other=1.0).to(tl.float32)
        bet = tl.load(beta_ptr + gc * (H * W) + idx, mask=m, other=0.0).to(tl.float32)
        yn = (v - mean) * rstd * gam + bet
        tl.store(y_ptr + n * (C * H * W) + gbase + idx, yn, mask=m)


@triton.jit
def _layernorm_kernel(
    x_ptr, gamma_ptr, beta_ptr, y_ptr,
    S,  # per-row normalized size = C*H*W
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    r = tl.program_id(0)
    base = x_ptr + r * S
    ybase = y_ptr + r * S

    offs = tl.arange(0, BLOCK_SIZE)

    # Pass 1: mean / variance over the whole row (loop tiles to cover any S)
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

    # Pass 2: normalize + affine (gamma/beta indexed by row offset), write to y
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
        S = C * H * W
        x = x.contiguous()
        dev = x.device
        dt = x.dtype

        gbuf = torch.empty((N, S), device=dev, dtype=dt)
        lbuf = torch.empty((N, S), device=dev, dtype=dt)

        gn_gamma = self.group_norm.weight.contiguous()
        gn_beta = self.group_norm.bias.contiguous()
        ln_gamma = self.layer_norm.weight.contiguous()
        ln_beta = self.layer_norm.bias.contiguous()

        _groupnorm_kernel[(N, C)](
            x, gn_gamma, gn_beta, gbuf, C, H, W, G, self.eps, BLOCK_SIZE=128,
        )
        _layernorm_kernel[(N * C,)](
            gbuf, ln_gamma, ln_beta, lbuf, S, self.eps, BLOCK_SIZE=128,
        )
        return lbuf.view(N, C, H, W)
