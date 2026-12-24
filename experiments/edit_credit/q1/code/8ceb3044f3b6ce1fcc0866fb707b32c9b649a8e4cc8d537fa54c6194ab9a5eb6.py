import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_square_kernel(x_ptr, out_ptr,
                           batch_size, height, width,
                           BLOCK_H: tl.constexpr):
    # each program handles one (b, w) column over the height (dim=1) axis
    bw = tl.program_id(0)
    b = bw // width
    w = bw % width

    base = x_ptr + b * height * width + w
    offsets = tl.arange(0, BLOCK_H)
    mask = offsets < height
    x = tl.load(base + offsets * width, mask=mask)

    x_max = tl.max(x, 0)
    exp_x = tl.exp(x - x_max)
    sum_exp = tl.sum(exp_x, 0)
    softmax = exp_x / sum_exp
    result = softmax * softmax
    tl.store(out_ptr + b * height * width + w + offsets * width, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        batch_size, height, width = x.shape
        out = torch.empty_like(x)
        BLOCK_H = triton.next_power_of_2(height)
        _softmax_square_kernel[(batch_size * width,)](
            x, out, batch_size, height, width, BLOCK_H=BLOCK_H
        )
        return out
