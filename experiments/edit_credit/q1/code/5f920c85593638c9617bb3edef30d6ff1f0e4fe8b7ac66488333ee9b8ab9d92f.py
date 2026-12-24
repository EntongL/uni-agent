import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _meshgrid_clamp_kernel(x_ptr, y_ptr, out_ptr, n, clamp_min, clamp_max, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BLOCK
    row_off = row + tl.arange(0, BLOCK)
    row_mask = row_off < n
    x_vals = tl.load(x_ptr + row_off, mask=row_mask, other=0.0)
    col_off = tl.arange(0, BLOCK)
    col_mask = col_off < n
    y_vals = tl.load(y_ptr + col_off, mask=col_mask, other=0.0)
    s = x_vals[:, None] + y_vals[None, :]
    s = tl.minimum(tl.maximum(s, clamp_min), clamp_max)
    out_off = row_off[:, None] * n + col_off[None, :]
    out_mask = row_mask[:, None] & col_mask[None, :]
    tl.store(out_ptr + out_off, s, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_min, clamp_max):
        super().__init__()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x, y):
        n = x.shape[0]
        out = torch.empty((n, n), dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _meshgrid_clamp_kernel[grid](
            x, y, out, n, self.clamp_min, self.clamp_max, BLOCK=BLOCK,
        )
        return out
