import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_prod_kernel(x_ptr, out_ptr, num_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=0.0)
    # log_softmax: x - log(sum(exp(x)))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax_vals = x - x_max - tl.log(sum_exp)
    # product along dim=1: use log-space for positive, handle sign
    # log_softmax values can be negative, so compute product directly
    # Use: prod = exp(sum(log(abs(v)))) * (-1)^(num_negative)
    abs_vals = tl.abs(log_softmax_vals)
    # avoid log(0) by adding small epsilon
    safe_abs = tl.where(abs_vals > 0, abs_vals, 1.0)
    log_prod = tl.sum(tl.log(safe_abs), axis=0)
    num_neg = tl.sum(tl.where(log_softmax_vals < 0, 1, 0), axis=0)
    # if any value is 0, product is 0
    has_zero = tl.sum(tl.where(abs_vals == 0, 1, 0), axis=0)
    sign = tl.where(num_neg % 2 == 0, 1.0, -1.0)
    result = tl.where(has_zero > 0, 0.0, tl.exp(log_prod) * sign)
    tl.store(out_ptr + row, result)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):
        out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(self.num_classes)
        _log_softmax_prod_kernel[(x.shape[0],)](x, out, self.num_classes, BLOCK_SIZE=BLOCK_SIZE)
        return out
