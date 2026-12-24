import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    p = e / s
    p0 = tl.sum(tl.where(offs == 0, p, 0.0), axis=0)
    p1 = tl.sum(tl.where(offs == 1, p, 0.0), axis=0)
    res = (p0 > 0.5) | (p1 > 0.5)
    tl.store(out_ptr + row, res)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), dtype=torch.bool, device=x.device)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _softmax_or_kernel[(M,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
