import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    # log-softmax along dim 1
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / sum_exp)
    # gelu (erf form)
    sqrt_half = 0.7071067811865476
    sqrt_two = 1.4142135623730951
    erf_arg = sqrt_half * log_softmax * sqrt_two
    # erf approximation via tanh: erf(z) ~= tanh(sqrt(2/pi)*z*(1+0.044715*z^2))
    z = sqrt_two * log_softmax
    t = tl.math.tanh(z * (1.0 + 0.044715 * z * z))
    gelu = 0.5 * log_softmax * (1.0 + t)
    tl.store(out_ptr + row * N + cols, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, N = x.shape
        BLOCK_N = triton.next_power_of_2(N)
        _logsoftmax_gelu_kernel[(rows,)](x, out, N, BLOCK_N=BLOCK_N)
        return out
