import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_silu_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    softmax = exp / tl.sum(exp, axis=0)
    silu = softmax * tl.sigmoid(softmax)
    tl.store(out_ptr + row * N + cols, silu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_silu_kernel[(rows,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
