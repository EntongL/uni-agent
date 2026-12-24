import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, OUT,
                    M, N,
                    BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(X + row * N + offs_n, mask=mask)
    x = tl.where(mask, x, float('-inf'))
    x_max = tl.max(x, 0)
    e = tl.exp(x - x_max)
    e_sum = tl.sum(e, 0)
    out = e / e_sum
    tl.store(OUT + row * N + offs_n, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
