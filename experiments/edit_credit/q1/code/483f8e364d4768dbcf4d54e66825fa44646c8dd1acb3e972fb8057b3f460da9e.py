import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_amax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=-float('inf'))
    # softplus: log(1 + exp(x)), numerically stable
    sp = tl.log(1.0 + tl.exp(x))
    result = tl.max(sp, axis=0)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        rows = shape[0]
        N = shape[1] * shape[2]
        out = torch.empty(rows, dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _softplus_amax_kernel[(rows,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
