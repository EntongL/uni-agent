import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _neg_softmax_row_kernel(X, O, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x_ptrs = X + row * N + offs_n
    x = tl.load(x_ptrs, mask=mask_n, other=float('-inf'))
    x = -x
    row_max = tl.max(x, 0)
    x_shifted = x - row_max
    exp_x = tl.exp(x_shifted)
    exp_x = tl.where(mask_n, exp_x, 0.0)
    row_sum = tl.sum(exp_x, 0)
    out = exp_x / row_sum
    out_ptrs = O + row * N + offs_n
    tl.store(out_ptrs, out, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        o = torch.empty_like(x)
        BLOCK_N = max(triton.next_power_of_2(N), 16)
        _neg_softmax_row_kernel[(M,)](x, o, N, BLOCK_N=BLOCK_N)
        return o
