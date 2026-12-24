import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_relu_cumsum_kernel(x_ptr, out_ptr,
                            n_cols,
                            BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * n_cols
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(base + cols, mask=mask, other=0.0)
    r = tl.maximum(x, 0.0)
    c = tl.cumsum(r, 0)
    tl.store(out_ptr + row * n_cols + cols, c, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_relu_cumsum_kernel[(B,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
