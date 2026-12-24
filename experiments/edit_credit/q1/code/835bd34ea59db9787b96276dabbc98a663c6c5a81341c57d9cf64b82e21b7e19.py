import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad1d_cos_kernel(x_ptr, out_ptr,
                      B, W, PL, PR,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * BLOCK_SIZE

    cols = col_start + tl.arange(0, BLOCK_SIZE)
    src = cols - PL

    in_bounds = cols < (W + PL + PR)
    valid_src = (src >= 0) & (src < W) & in_bounds

    vals = tl.load(x_ptr + row * W + src, mask=valid_src, other=0.0)
    vals = tl.cos(vals)

    tl.store(out_ptr + row * (W + PL + PR) + cols, vals, mask=in_bounds)


class ModelNew(nn.Module):
    def __init__(self, padding_size, padding_value):
        super().__init__()
        pl, pr = int(padding_size[0]), int(padding_size[1])
        self.padding_size = (pl, pr)
        self.padding_value = float(padding_value)

    def forward(self, x):
        B, W = x.shape
        pl, pr = self.padding_size
        total = W + pl + pr
        x = x.contiguous()
        out = torch.empty((B, total), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        grid = (B, triton.cdiv(total, BLOCK_SIZE))
        _pad1d_cos_kernel[grid](x, out, B, W, pl, pr, BLOCK_SIZE=BLOCK_SIZE)
        return out
