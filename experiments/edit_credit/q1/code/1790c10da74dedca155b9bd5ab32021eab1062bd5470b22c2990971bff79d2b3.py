import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardshrink_cumprod_kernel(x_ptr, out_ptr, threshold, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    acc = tl.full([BLOCK_N], 1.0, dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < N
        v = tl.load(base + offs, mask=mask, other=0.0)
        v = tl.where((v > threshold) | (v < -threshold), v, 0.0)
        acc = acc * v
        tl.store(out_ptr + row * N + offs, acc, mask=mask)
        acc = tl.where(mask, acc, 1.0)


class ModelNew(nn.Module):
    def __init__(self, shrink_threshold):
        super().__init__()
        self.shrink_threshold = shrink_threshold

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_N = 128
        grid = (rows,)
        _hardshrink_cumprod_kernel[grid](
            x, out, self.shrink_threshold, cols, BLOCK_N=BLOCK_N
        )
        return out
