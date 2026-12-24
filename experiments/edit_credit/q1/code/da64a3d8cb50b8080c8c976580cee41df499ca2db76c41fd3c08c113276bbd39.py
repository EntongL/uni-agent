import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_hardtanh_sigmoid_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    m = tl.minimum(tl.maximum(m, -1.0), 1.0)
    y = tl.sigmoid(m)
    tl.store(Out + row, y)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        rows, cols = x.shape
        out = torch.empty((rows,), dtype=x.dtype, device=x.device)
        BLOCK_N = triton.next_power_of_2(cols)
        _max_hardtanh_sigmoid_kernel[(rows,)](x, out, cols, BLOCK_N=BLOCK_N)
        return out
