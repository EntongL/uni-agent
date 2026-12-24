import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_pow_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    x_shifted = x - x_max
    exp = tl.exp(x_shifted)
    denom = tl.sum(exp, axis=0)
    log_softmax = x_shifted - tl.log(denom)
    result = tl.math.exp2(0) * log_softmax * log_softmax
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = input_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_pow_kernel[(rows,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
