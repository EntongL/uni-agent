import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_gelu_kernel(x_ptr, out_ptr, num_features,
                            BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=float('-inf'))
    # log-softmax along dim=1
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    log_softmax = tl.log(exp) - tl.log(sum_exp)
    # gelu (exact erf form)
    result = 0.5 * log_softmax * (1.0 + tl.erf(log_softmax / tl.sqrt(2.0)))
    tl.store(out_ptr + row * num_features + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        num_rows, num_features = x.shape
        BLOCK = triton.next_power_of_2(num_features)
        _logsoftmax_gelu_kernel[(num_rows,)](
            x, out, num_features, BLOCK=BLOCK,
        )
        return out
