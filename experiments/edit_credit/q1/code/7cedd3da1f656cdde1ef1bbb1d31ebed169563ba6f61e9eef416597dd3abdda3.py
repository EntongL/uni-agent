import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_multiply_kernel(X, OUT, B, C, H, W, SF, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    b = tl.program_id(2)

    row0 = pid_h * BLOCK_H
    col0 = pid_w * BLOCK_W
    offs_h = row0 + tl.arange(0, BLOCK_H)
    offs_w = col0 + tl.arange(0, BLOCK_W)

    # per-channel max across C for this (b, h, w) location
    cmax = tl.full([BLOCK_H, BLOCK_W], float("-inf"), dtype=X.dtype.element_ty)
    for c in tl.range(0, C):
        base = ((b * C + c) * H + offs_h[:, None]) * W + offs_w[None, :]
        val = tl.load(X + base)
        cmax = tl.maximum(cmax, val)

    for c in tl.range(0, C):
        base = ((b * C + c) * H + offs_h[:, None]) * W + offs_w[None, :]
        val = tl.load(X + base)
        out = val * SF * cmax
        tl.store(OUT + base, out)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor
        self.dims = dims

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        out = torch.empty_like(x)

        BLOCK_H = 32
        BLOCK_W = 32
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), B)
        _max_multiply_kernel[grid](
            x, out, B, C, H, W, float(self.scaling_factor),
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
