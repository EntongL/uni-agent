import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, num_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * num_cols + cols, mask=mask, other=float('-inf'))
    # log-softmax along dim 1
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / sum_exp)
    # gelu (tanh approximation)
    inner = 0.7978845608028654 * (log_softmax + 0.044715 * log_softmax * log_softmax * log_softmax)
    tanh_inner = 2.0 / (1.0 + tl.exp(-2.0 * inner)) - 1.0
    gelu = 0.5 * log_softmax * (1.0 + tanh_inner)
    tl.store(out_ptr + row * num_cols + cols, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows, num_cols = x.shape
        BLOCK = triton.next_power_of_2(num_cols)
        _logsoftmax_gelu_kernel[(num_rows,)](x, out, num_cols, BLOCK=BLOCK)
        return out
