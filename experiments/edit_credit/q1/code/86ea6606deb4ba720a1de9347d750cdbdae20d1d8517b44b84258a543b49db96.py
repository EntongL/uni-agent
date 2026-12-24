import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_isinf_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    total = tl.sum(exp, axis=0)
    result = exp / total
    out = tl.abs(result) == float('inf')
    tl.store(Out + row * N + cols, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x2 = x.contiguous()
        rows = x2.shape[0]
        n = x2.shape[1]
        block_n = triton.next_power_of_2(n)
        _softmax_isinf_kernel[(rows,)](x2, out, n, BLOCK_N=block_n)
        return out
