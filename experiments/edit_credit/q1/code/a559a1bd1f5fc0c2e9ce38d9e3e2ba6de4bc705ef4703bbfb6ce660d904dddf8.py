import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_kernel(X, OUT, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x_ptr = X + row * N + cols
    x = tl.load(x_ptr, mask=mask)
    # log_softmax over dim=1 (columns)
    x_max = tl.max(x, 0)
    x_shifted = x - x_max
    exp_x = tl.exp(x_shifted)
    sum_exp = tl.sum(exp_x, 0)
    log_sum_exp = tl.log(sum_exp)
    result = x - x_max - log_sum_exp - 0.5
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
        # Each program handles one row, one block of columns
        grid = (M, 1)
        _log_softmax_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
