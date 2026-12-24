import torch
import torch.nn as nn
import triton
import triton.language as tl

_TL_TENSOR = tl.core.tensor


@triton.jit
def _gn_fwd(x_ptr, mean_ptr, rstd_ptr, out_ptr,
            B, C, S, eps, eps_sqrt,
            BLOCK_C: tl.constexpr, S_PER_ITER: tl.constexpr,
            NUM_WARPS: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1)
    cb = tl.program_id(2)
    c_base = cb * BLOCK_C
    cc = c_base + tl.arange(0, BLOCK_C)

    base = b * C * S + c_base * S
    x_off = base + cc[:, None] * S + tl.arange(0, S)[None, :]
    m = tl.zeros((BLOCK_C, S), tl.float32)
    ss = tl.zeros((BLOCK_C, S), tl.float32)
    for it in range(0, S // S_PER_ITER):
        xi = tl.load(x_ptr + x_off)
        xf = xi.to(tl.float32)
        m += xf
        ss += xf * xf
        x_off += S_PER_ITER

    mean = tl.sum(m, 1) / S
    var = tl.sum(ss, 1) / S - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)

    tl.store(mean_ptr + b * C + cc, mean)
    tl.store(rstd_ptr + b * C + cc, rstd)

    rstd_row = rstd[:, None]
    mean_row = mean[:, None]
    x_off = base + cc[:, None] * S + tl.arange(0, S)[None, :]
    for it in range(0, S // S_PER_ITER):
        xf = tl.load(x_ptr + x_off).to(tl.float32)
        y = (xf - mean_row) * rstd_row
        tl.store(out_ptr + x_off, y)
        x_off += S_PER_ITER


@triton.jit
def _gn_affine(y_ptr, gamma_ptr, beta_ptr, out_ptr,
               C, eps_sqrt,
               BLOCK_C: tl.constexpr, S_PER_ITER: tl.constexpr,
               NUM_WARPS: tl.constexpr):
    b = tl.program_id(0)
    cb = tl.program_id(2)
    c_base = cb * BLOCK_C
    cc = c_base + tl.arange(0, BLOCK_C)

    base = b * C * S + c_base * S
    g = tl.load(gamma_ptr + c_base + cc)
    be = tl.load(beta_ptr + c_base + cc)
    g3 = _TL_TENSOR._broadcast_to(g, (BLOCK_C, S_PER_ITER))
    be3 = _TL_TENSOR._broadcast_to(be, (BLOCK_C, S_PER_ITER))

    y_off = base + cc[:, None] * S + tl.arange(0, S_PER_ITER)[None, :]
    for it in range(0, S // S_PER_ITER):
        y = tl.load(y_ptr + y_off)
        o = y * g3 + be3
        tl.store(out_ptr + y_off, o)
        y_off += S_PER_ITER


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(
            num_groups=num_features, num_channels=num_features, eps=eps, affine=affine
        )
        self.affine = affine
        self.eps = float(eps)
        self.C = num_features

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        S = H * W
        dev = x.device
        eps = self.eps

        mean = torch.empty((B, C), dtype=torch.float32, device=dev)
        rstd = torch.empty((B, C), dtype=torch.float32, device=dev)

        BLOCK_C = 64
        S_PER_ITER = 1024
        NUM_WARPS = 4
        assert S % S_PER_ITER == 0, "S must be a multiple of S_PER_ITER"

        y = torch.empty_like(x)
        _gn_fwd[(B, C // BLOCK_C, 1)](
            x, mean, rstd, y,
            B, C, S, eps, eps ** 0.5,
            BLOCK_C=BLOCK_C, S_PER_ITER=S_PER_ITER, NUM_WARPS=NUM_WARPS,
            num_warps=NUM_WARPS,
        )

        if self.affine:
            out = torch.empty_like(x)
            _gn_affine[(B, C // BLOCK_C, 1)](
                y, self.group_norm.weight, self.group_norm.bias, out,
                C, eps ** 0.5,
                BLOCK_C=BLOCK_C, S_PER_ITER=S_PER_ITER, NUM_WARPS=NUM_WARPS,
                num_warps=NUM_WARPS,
            )
            return out
        return y
