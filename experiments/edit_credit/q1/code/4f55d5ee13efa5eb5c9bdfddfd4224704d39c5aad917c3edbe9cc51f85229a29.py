import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, M, N: tl.constexpr, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * N
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(base + offs, mask=mask, other=float('-inf'))

    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    r = tl.exp(p)

    tl.store(out_ptr + row * N + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = x.shape
        N = shape[-1]
        total = x.numel() // N
        x2 = x.reshape(total, N)
        out = torch.empty_like(x2)

        BLOCK_N = triton.next_power_of_2(N)
        _softmax_exp_kernel[(total,)](x2, out, total, N=N, BLOCK_N=BLOCK_N)

        return out.reshape(shape)
