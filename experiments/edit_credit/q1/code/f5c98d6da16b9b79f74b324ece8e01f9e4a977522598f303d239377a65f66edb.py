import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x_ptr = X + row * N + cols
    x = tl.load(x_ptr, mask=mask, other=float('-inf'))
    # log_softmax over dim=1 (columns)
    x_max = tl.max(x, 0)
    x_shifted = tl.where(mask, x - x_max, float('-inf'))
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, 0)
    log_sum_exp = tl.log(sum_exp)
    result = tl.where(mask, x - x_max - log_sum_exp - 0.5, 0.0)
    out_ptr = OUT + row * N + cols
    tl.store(out_ptr, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        grid = (M,)
        _log_softmax_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
