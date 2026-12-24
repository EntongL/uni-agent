import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_dim1_kernel(X, Out,
                         N,
                         BLOCK_N: tl.constexpr):
    row_idx = tl.program_id(0)

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    x_ptr = X + row_idx * N + offs_n
    x = tl.load(x_ptr, mask=mask_n, other=float('-inf'))

    x_max = tl.max(x, 0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, 0)
    result = exp_x / sum_exp

    out_ptr = Out + row_idx * N + offs_n
    tl.store(out_ptr, result, mask=mask_n)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.detach(x)
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        grid = (M,)
        _softmax_dim1_kernel[grid](x, out, N, BLOCK_N=BLOCK_N)
        return out
