import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, axis=0)
    y = e / e_sum
    isinf = (y == float('inf')) | (y == float('-inf'))
    tl.store(Out + row * N + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        rows = shape[0]
        n = shape[1]
        out = torch.empty(shape, dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(n)
        _softmax_isinf_kernel[(rows,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
