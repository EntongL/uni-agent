import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_min_sigmoid_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    vals = tl.load(base + offs, mask=mask, other=float("inf"))
    m = tl.min(vals, axis=0)
    sig = tl.sigmoid(m)
    tl.store(out_ptr + row, sig)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _row_min_sigmoid_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
