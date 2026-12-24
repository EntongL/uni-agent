import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sum_dim1_nan_to_num_kernel(
    X, OUT,
    M, C, H, W,
    BLOCK_M: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    m0 = pid * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_w = tl.arange(0, BLOCK_W)
    offs_h = tl.arange(0, 1)

    base = X + (offs_m[:, None, None] * C + offs_h[None, :, None] * W + offs_w[None, None, :])
    acc = tl.zeros((BLOCK_M, 1, BLOCK_W), dtype=tl.float32)
    for c in tl.static_range(C):
        x = tl.load(base + c * (H * W), mask=(offs_m[:, None, None] < M), other=0.0)
        acc += x
    acc = tl.where(tl.math.isnan(acc), 0.0, acc)
    out_off = offs_m[:, None, None] * (H * W) + offs_h[None, :, None] * W + offs_w[None, None, :]
    tl.store(OUT + out_off, acc, mask=(offs_m[:, None, None] < M))


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        M, C, H, W = x.shape
        out = torch.empty((M, 1, H, W), device=x.device, dtype=x.dtype)
        BM = 32
        grid = (triton.cdiv(M, BM),)
        _sum_dim1_nan_to_num_kernel[grid](
            x, out, M, C, H, W, BLOCK_M=BM, BLOCK_W=W
        )
        return out
