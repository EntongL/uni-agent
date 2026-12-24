import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_exp_dim1(
    x_ptr, out_ptr, height, width,
    BLOCK_H: tl.constexpr,
):
    # Each program handles one (batch, width) column.
    # pid = b * width + w
    # Softmax is along dim=1 (height axis).
    pid = tl.program_id(0)
    b = pid // width
    w = pid % width
    # base index for this column: b * height * width + w
    base = b * height * width + w
    offs = tl.arange(0, BLOCK_H)
    mask = offs < height
    # load the column: x[b, :, w]
    x = tl.load(x_ptr + base + offs * width, mask=mask, other=float('-inf'))
    row_max = tl.max(x)
    exp_x = tl.exp(x - row_max)
    row_sum = tl.sum(exp_x)
    softmax_x = exp_x / row_sum
    result = tl.exp(softmax_x)
    tl.store(out_ptr + base + offs * width, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        batch, height, width = x.shape
        BLOCK_H = triton.next_power_of_2(height)
        grid = (batch * width,)
        _softmax_exp_dim1[grid](x, out, height, width, BLOCK_H=BLOCK_H)
        return out
