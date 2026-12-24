import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Out,
                    M, N,
                    BLOCK_SIZE_N: tl.constexpr):
    row_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE_N)
    mask = cols < N

    x_ptrs = X + row_idx * N + cols
    x = tl.load(x_ptrs, mask=mask, other=float('-inf'))

    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, axis=0)
    result = exp_x / sum_exp

    out_ptrs = Out + row_idx * N + cols
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE_N = triton.next_power_of_2(N)
        _softmax_kernel[(M,)](x, out, M, N, BLOCK_SIZE_N=BLOCK_SIZE_N)
        return out
