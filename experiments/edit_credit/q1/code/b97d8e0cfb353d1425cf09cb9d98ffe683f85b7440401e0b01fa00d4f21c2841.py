import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x is [rows, N] (each row flattened). softplus elementwise, then amax over the row.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    sp = tl.log(1.0 + tl.exp(x))
    tl.store(out_ptr + row, tl.max(sp, axis=0))


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = shape[0]
        cols = x.numel() // rows
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(cols)
        _softplus_amax_kernel[(rows,)](x, out, cols, BLOCK=BLOCK)
        return out.tolist()
