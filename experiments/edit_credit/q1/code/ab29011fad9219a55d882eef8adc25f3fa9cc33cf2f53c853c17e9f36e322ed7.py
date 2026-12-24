import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_or_kernel(X, OUT, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float("-inf"))
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    p = e / s
    p0 = tl.sum(tl.where(offs == 0, p, 0.0), 0)
    p1 = tl.sum(tl.where(offs == 1, p, 0.0), 0)
    res = (p0 > 0.5) | (p1 > 0.5)
    tl.store(OUT + row, res)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(max(N, 2))
        _softmax_or_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
