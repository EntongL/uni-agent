import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_log_softmax_kernel(
    x_ptr, out_ptr, num_features, negative_slope,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    base = x_ptr + row * num_features
    offs = tl.arange(0, BLOCK)
    mask = offs < num_features
    x = tl.load(base + offs, mask=mask, other=float('-inf'))
    # LeakyReLU
    x = tl.where(x > 0, x, negative_slope * x)
    # log_softmax along dim=1
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    sum_exp = tl.sum(exp, axis=0)
    out = tl.log(exp) - tl.log(sum_exp)
    tl.store(out_ptr + row * num_features + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, negative_slope):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x):
        out = torch.empty_like(x)
        num_features = x.shape[1]
        BLOCK = triton.next_power_of_2(num_features)
        grid = (x.shape[0],)
        _leaky_relu_log_softmax_kernel[grid](
            x, out, num_features, self.negative_slope,
            BLOCK=BLOCK,
        )
        return out
