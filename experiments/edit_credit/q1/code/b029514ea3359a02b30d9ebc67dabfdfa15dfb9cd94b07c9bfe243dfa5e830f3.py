import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    # logsoftmax: x - logsumexp(x)
    shifted = x - x_max
    exp_shifted = tl.exp(shifted)
    log_sum_exp = tl.log(tl.sum(exp_shifted, axis=0))
    log_softmax = shifted - log_sum_exp
    # gelu (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt_2 = tl.sqrt(2.0)
    erf_val = tl.math.erf(log_softmax / sqrt_2)
    gelu = 0.5 * log_softmax * (1.0 + erf_val)
    tl.store(out_ptr + row * n_cols + cols, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_rows, n_cols = x.shape
        BLOCK = triton.next_power_of_2(n_cols)
        _logsoftmax_gelu_kernel[(n_rows,)](x, out, n_cols, BLOCK=BLOCK)
        return out
