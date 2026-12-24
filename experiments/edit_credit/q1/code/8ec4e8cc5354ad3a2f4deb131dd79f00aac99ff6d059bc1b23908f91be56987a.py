import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(x_ptr, out_ptr, batch, height, width, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // width
    w = pid % width
    rows = tl.arange(0, BLOCK_H)
    mask = rows < height
    base = b * height * width + w
    x = tl.load(x_ptr + base + rows * width, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    softmax = exp_x / tl.sum(exp_x, axis=0)
    result = tl.exp(softmax)
    tl.store(out_ptr + base + rows * width, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        BLOCK_H = triton.next_power_of_2(height)
        grid = (batch * width,)
        _softmax_exp_kernel[grid](x, out, batch, height, width, BLOCK_H=BLOCK_H)
        return out
