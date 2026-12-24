import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_kernel(
    x_ptr, out_ptr, n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # softmax along dim=1: input is (batch, height, width)
    # each program handles one batch row (height*width elements)
    row_max = tl.max(x)
    exp_x = tl.exp(x - row_max)
    row_sum = tl.sum(exp_x)
    softmax_x = exp_x / row_sum
    result = tl.exp(softmax_x)
    tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _softmax_exp_fused(
    x_ptr, out_ptr, width,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    # each program handles one row: pid = batch * height + row
    row_start = pid * width
    offs = tl.arange(0, BLOCK_W)
    mask = offs < width
    x = tl.load(x_ptr + row_start + offs, mask=mask)
    row_max = tl.max(x)
    exp_x = tl.exp(x - row_max)
    row_sum = tl.sum(exp_x)
    softmax_x = exp_x / row_sum
    result = tl.exp(softmax_x)
    tl.store(out_ptr + row_start + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        rows = batch * height
        BLOCK_W = triton.next_power_of_2(width)
        grid = (rows,)
        _softmax_exp_fused[grid](x, out, width, BLOCK_W=BLOCK_W)
        return out
