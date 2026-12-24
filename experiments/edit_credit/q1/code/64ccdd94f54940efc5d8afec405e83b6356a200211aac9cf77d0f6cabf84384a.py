import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _all_argmax_kernel(
    x_ptr, out_ptr,
    dim, height, width,
    threshold,
    BATCH: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    h = tl.program_id(0)
    w = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    dmask = d < dim
    b = tl.arange(0, BATCH)
    ptr = x_ptr + ((b[:, None] * dim + d[None, :]) * height + h) * width + w
    vals = tl.load(ptr, mask=dmask[None, :], other=-1e30)
    over = (vals > threshold).to(tl.float32)
    all_over = tl.min(over, axis=1) > 0.5
    idx = tl.where(all_over, b, -1)
    best = tl.max(idx, axis=0)
    tl.store(out_ptr + h * width + w, best)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(nn.Module):
    def __init__(self, input_dim, threshold_value, argmax_dim):
        super().__init__()
        self.threshold_value = threshold_value
        self.argmax_dim = argmax_dim

    def forward(self, x):
        batch, dim, height, width = x.shape
        out = torch.empty((height, width), device=x.device, dtype=torch.int64)
        grid = (height, width)
        BLOCK_D = _next_pow2(dim)
        BATCH = _next_pow2(batch)
        _all_argmax_kernel[grid](
            x, out,
            dim, height, width,
            self.threshold_value,
            BATCH=BATCH, BLOCK_D=BLOCK_D,
        )
        return out
