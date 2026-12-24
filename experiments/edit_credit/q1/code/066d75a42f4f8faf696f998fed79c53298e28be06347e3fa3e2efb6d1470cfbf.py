import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_logical_or_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    softmax = exp / denom
    v0 = tl.load(X + row * N + 0)
    v1 = tl.load(X + row * N + 1)
    s0 = tl.exp(v0 - x_max) / denom
    s1 = tl.exp(v1 - x_max) / denom
    result = (s0 > 0.5) | (s1 > 0.5)
    tl.store(Out + row, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super(ModelNew, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty(x.shape[0], dtype=torch.bool, device=x.device)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_logical_or_kernel[(x.shape[0],)](x, out, N, BLOCK_N=BLOCK_N)
        return out
