import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_dim1_nan_to_num_kernel(
    X, OUT,
    M,
    C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    OUT_DT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    m0 = pid * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_w = tl.arange(0, BLOCK_W)
    offs_h = tl.arange(0, 1)

    base = X + (offs_m[:, None, None] * C + offs_h[None, :, None] * W + offs_w[None, None, :])
    acc = tl.zeros((BLOCK_M, 1, BLOCK_W), dtype=tl.float64)
    for c in tl.static_range(C):
        x = tl.load(base + c * (H * W), mask=(offs_m[:, None, None] < M), other=0.0)
        acc += x.to(tl.float64)

    # nan_to_num default semantics: NaN -> 0.0, +inf -> +fmax, -inf -> -fmax.
    # NaN-free predicate (no tl.isnan): finite <=> x == x and |x| < fmax.
    fmax = 3.4028234663852886e38
    finite = (acc == acc) & (acc < fmax) & (acc > -fmax)
    acc = tl.where(finite, acc, 0.0)
    acc = tl.minimum(acc, fmax)
    acc = tl.maximum(acc, -fmax)

    out_off = offs_m[:, None, None] * (H * W) + offs_h[None, :, None] * W + offs_w[None, None, :]
    tl.store(OUT + out_off, acc.to(OUT_DT), mask=(offs_m[:, None, None] < M))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, H, W = x.shape
        out = torch.empty((M, 1, H, W), device=x.device, dtype=x.dtype)
        BM = 32
        grid = (triton.cdiv(M, BM),)
        _sum_dim1_nan_to_num_kernel[grid](
            x, out, M, C, H, W, x.dtype, BLOCK_M=BM, BLOCK_W=W
        )
        return out
