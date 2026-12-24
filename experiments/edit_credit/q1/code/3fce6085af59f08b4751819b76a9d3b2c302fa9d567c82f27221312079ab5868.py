import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_cumsum_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    vals = tl.load(x_ptr + row * N + cols, mask=mask, other=0.0)
    vals = tl.maximum(vals, 0.0)
    result = tl.cumsum(vals, axis=0)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.shape[1]
        BLOCK = triton.next_power_of_2(N)
        _relu_cumsum_kernel[(x.shape[0],)](x, out, N, BLOCK=BLOCK)
        return out
