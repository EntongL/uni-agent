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
    log_softmax = x - x_max - tl.log(sum_exp)
    # product along dim=1
    result = tl.prod(log_softmax, axis=0)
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
