import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=float('inf'))
    m = tl.min(vals, axis=0)
    result = tl.sigmoid(m)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _min_sigmoid_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
