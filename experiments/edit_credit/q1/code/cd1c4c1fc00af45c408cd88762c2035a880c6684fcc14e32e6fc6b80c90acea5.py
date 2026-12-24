import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_softmax_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = -x
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    out = e / tl.sum(e, axis=0)
    tl.store(out_ptr + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        M, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _neg_softmax_kernel[(M,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
