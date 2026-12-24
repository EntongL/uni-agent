import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_clamp_kernel(x_ptr, y_ptr, out_ptr, n, total, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    row = off // n
    col = off % n
    x_vals = tl.load(x_ptr + row, mask=mask, other=0.0)
    y_vals = tl.load(y_ptr + col, mask=mask, other=0.0)
    s = x_vals + y_vals
    s = tl.minimum(tl.maximum(s, clamp_min), clamp_max)
    tl.store(out_ptr + off, s, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x, y):
        n = x.shape[0]
        total = n * n
        out = torch.empty((n, n), dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_clamp_kernel[grid](
            x, y, out, n, total, self.clamp_min, self.clamp_max, BLOCK=BLOCK,
        )
        return out
