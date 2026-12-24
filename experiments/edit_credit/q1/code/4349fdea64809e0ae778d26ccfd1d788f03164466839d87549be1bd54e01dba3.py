import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _min_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=float('inf'))
    mn = tl.min(vals, axis=0)
    sig = tl.sigmoid(mn)
    tl.store(out_ptr + row, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(1, N))
        _min_sigmoid_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
