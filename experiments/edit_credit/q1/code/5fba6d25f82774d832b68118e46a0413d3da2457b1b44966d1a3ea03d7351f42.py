import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(x_ptr, out_ptr, height, width, BLOCK: tl.constexpr):
    # Each program handles one (batch, width) pair, softmax over height
    pid = tl.program_id(0)
    w_idx = pid % width
    b_idx = pid // width
    # elements are at x[b_idx, h, w_idx] = x_ptr[(b_idx * height + h) * width + w_idx]
    # stride along h is width
    base = (b_idx * height) * width + w_idx
    offs = tl.arange(0, BLOCK)
    mask = offs < height
    x = tl.load(x_ptr + base + offs * width, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    softmax = exp / total
    result = tl.cos(softmax)
    tl.store(out_ptr + base + offs * width, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        batch, height, width = x.shape
        N = height
        BLOCK = triton.next_power_of_2(N)
        grid = (batch * width,)
        _softmax_cos_kernel[grid](x, out, height, width, BLOCK=BLOCK)
        return out
