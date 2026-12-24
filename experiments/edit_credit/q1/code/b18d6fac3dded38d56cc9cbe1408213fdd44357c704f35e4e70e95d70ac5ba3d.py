import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, width, height, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    x = tl.load(x_ptr + row * width + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    softmax = exp_x / tl.sum(exp_x, axis=0)
    result = tl.exp(softmax)
    tl.store(out_ptr + row * width + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch_size, height, width = x.shape
        BLOCK_W = triton.next_power_of_2(width)
        _softmax_exp_kernel[(batch_size * height,)](
            x, out, width, height, BLOCK_W=BLOCK_W
        )
        return out
