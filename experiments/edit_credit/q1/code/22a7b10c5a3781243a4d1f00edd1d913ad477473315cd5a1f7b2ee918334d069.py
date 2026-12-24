import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _round_log_softmax_kernel(x, out,
                              batch_size, num_features,
                              BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = row * num_features
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < num_features
    x_vals = tl.load(x + base + offs, mask=mask)
    x_vals = tl.round(x_vals)
    x_max = tl.max(x_vals, 0)
    exp_vals = tl.exp(x_vals - x_max)
    sum_exp = tl.sum(exp_vals, 0)
    log_sum = tl.log(sum_exp)
    result = x_vals - x_max - log_sum
    tl.store(out + base + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, num_features = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(num_features)
        _round_log_softmax_kernel[(batch_size,)](
            x, out, batch_size, num_features,
            BLOCK_SIZE=BLOCK_SIZE
        )
        return out
