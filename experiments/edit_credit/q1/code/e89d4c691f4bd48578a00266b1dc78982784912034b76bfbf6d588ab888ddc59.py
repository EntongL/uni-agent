import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _row_softmax_kernel(x_ptr, out_ptr,
                        M, N,
                        BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + base + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, 0)
    y = e / e_sum
    y = tl.where(mask, y, 0.0)
    tl.store(out_ptr + base + offs, y)


def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p <<= 1
    return p


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = torch.detach(x)
        if inp.ndim == 1:
            inp2d = inp.reshape(1, -1)
        else:
            inp2d = inp.reshape(-1, inp.shape[-1])
        M, N = inp2d.shape
        out = torch.empty_like(inp2d)
        BLOCK_SIZE = max(_next_pow2(N), 16)
        _row_softmax_kernel[(M,)](inp2d, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        if x.ndim == 1:
            return out.reshape(inp.shape)
        return out.reshape(x.shape)
