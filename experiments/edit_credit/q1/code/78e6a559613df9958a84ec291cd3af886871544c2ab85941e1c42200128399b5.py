import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _log_softmax_prod_kernel(x_ptr, out_ptr, num_features, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < num_features
    x = tl.load(x_ptr + row * num_features + cols, mask=mask, other=float('-inf'))
    # log_softmax: x - log(sum(exp(x)))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    # masked elements have x=-inf, so exp(-inf - x_max) = 0, which is correct
    sum_exp = tl.sum(exp_x, axis=0)
    log_softmax_vals = x - x_max - tl.log(sum_exp)
    # For masked elements, log_softmax_vals = -inf - x_max - log(sum_exp) = -inf
    # We need to set them to 0 for the product (multiplying by 1)
    # Actually for product, we want masked elements to contribute 1 (identity)
    # So set log of abs to 0 for masked elements
    log_softmax_vals = tl.where(mask, log_softmax_vals, 0.0)
    # Now compute product: prod = exp(sum(log(abs(v)))) * (-1)^(num_negative)
    abs_vals = tl.abs(log_softmax_vals)
    # masked elements have abs_vals = 0, log(0) = -inf, so we need to handle
    safe_abs = tl.where(abs_vals > 0, abs_vals, 1.0)
    log_prod = tl.sum(tl.log(safe_abs), axis=0)
    num_neg = tl.sum(tl.where(log_softmax_vals < 0, 1, 0), axis=0)
    has_zero = tl.sum(tl.where((abs_vals == 0) & mask, 1, 0), axis=0)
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
