import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_softmax_kernel(x_ptr, out_ptr, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    s = tl.sigmoid(x)
    s_max = tl.max(s, axis=0)
    e = tl.exp(s - s_max)
    e = tl.where(mask, e, 0.0)
    denom = tl.sum(e, axis=0)
    result = e / denom
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _sigmoid_softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
