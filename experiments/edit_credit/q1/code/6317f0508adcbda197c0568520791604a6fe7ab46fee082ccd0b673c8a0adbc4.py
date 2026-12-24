import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    s = tl.sum(e, axis=0)
    p = e / s

    out = tl.exp(p)
    tl.store(out_ptr + row * N + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_exp_kernel[(M,)](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
