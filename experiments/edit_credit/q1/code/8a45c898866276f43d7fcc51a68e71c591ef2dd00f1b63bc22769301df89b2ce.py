import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, num_features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=-float('inf'))
    # log-softmax along dim=1
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp / sum_exp)
    # gelu (exact erf form)
    result = 0.5 * log_softmax * (1.0 + tl.math.erf(log_softmax * 0.7071067811865476))
    tl.store(out_ptr + row * num_features + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_features = x.shape[1]
        BLOCK = triton.next_power_of_2(num_features)
        _logsoftmax_gelu_kernel[(x.shape[0],)](x, out, num_features, BLOCK=BLOCK)
        return out
