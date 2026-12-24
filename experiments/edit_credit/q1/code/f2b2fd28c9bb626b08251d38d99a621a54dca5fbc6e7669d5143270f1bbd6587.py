import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(
    x_ptr, gamma_ptr, beta_ptr, y_ptr,
    G, S,  # S = (C // G) * H * W
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)
    g = tl.program_id(1)

    base = x_ptr + n * (G * S)
    gamma_base = gamma_ptr + g * S
    beta_base = beta_ptr + g * S

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S

    # Pass 1: mean
    sum_val = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    sumsq_val = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, S, BLOCK_SIZE):
        idx = start + offs
        m = idx < S
        v = tl.load(base + g * S + idx, mask=m, other=0.0).to(tl.float32)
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
        v = tl.load(base + g * S + idx, mask=m, other=0.0).to(tl.float32)
        gam = tl.load(gamma_base + idx, mask=m, other=1.0).to(tl.float32)
        bet = tl.load(beta_base + idx, mask=m, other=0.0).to(tl.float32)
        yn = (v - mean) * rstd * gam + bet
        tl.store(y_ptr + n * (G * S) + g * S + idx, yn, mask=m)


@triton.jit
def _layernorm_kernel(
    x_ptr, gamma_ptr, beta_ptr, y_ptr,
    S,  # normalized_shape product
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    n = tl.program_id(0)

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < S

    base = x_ptr + n * S
    v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(v) / S
    d = v - mean
    var = tl.sum(d * d) / S
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    gam = tl.load(gamma_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    bet = tl.load(beta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = d * rstd * gam + bet
    tl.store(y_ptr + n * S + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_groups, num_channels, normalized_shape, eps, affine):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels, eps=eps, affine=affine)
        self.layer_norm = nn.LayerNorm(normalized_shape, eps=eps, elementwise_affine=affine)
        self.G = num_groups
        self.C = num_channels
        self.eps = eps
        self.affine = affine
        self.norm_shape = tuple(normalized_shape)
        self.S2 = 1
        for s in self.norm_shape:
            self.S2 *= s

    def forward(self, x):
        N, C, H, W = x.shape
        G = self.G
        S = (C // G) * H * W
        x = x.contiguous()
        dev = x.device
        dt = x.dtype

        gbuf = torch.empty((N, G * S), device=dev, dtype=dt)
        lbuf = torch.empty((N, self.S2), device=dev, dtype=dt)

        gn_gamma = self.group_norm.weight
        gn_beta = self.group_norm.bias
        ln_gamma = self.layer_norm.weight
        ln_beta = self.layer_norm.bias

        gn_gamma_c = gn_gamma.contiguous()
        gn_beta_c = gn_beta.contiguous()
        ln_gamma_c = ln_gamma.contiguous()
        ln_beta_c = ln_beta.contiguous()

        _groupnorm_kernel[(N, G)](
            x, gn_gamma_c, gn_beta_c, gbuf, G, S, self.eps, BLOCK_SIZE=128,
        )
        _layernorm_kernel[(N,)](
            gbuf, ln_gamma_c, ln_beta_c, lbuf, self.S2, self.eps, BLOCK_SIZE=4096,
        )
        return lbuf.view(N, C, H, W)
