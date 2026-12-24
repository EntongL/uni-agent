import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(X, Y, M, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    base = X + row * M + offs_n
    x = tl.load(base, mask=mask, other=float('-inf'))

    # Softmax over dim=1 (the N axis).
    m = tl.max(x, 0)
    e = tl.exp(x - m)
    s = tl.sum(e, 0)
    sm = e / s
    # exp(softmax)
    out = tl.exp(sm)
    tl.store(Y + row * M + offs_n, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.shape[1]
        y = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _softmax_exp_kernel[(x.shape[0],)](x, y, N, N, BLOCK_N=BLOCK_N)
        return y
