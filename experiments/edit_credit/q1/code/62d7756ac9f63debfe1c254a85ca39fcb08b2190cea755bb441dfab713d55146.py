import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_sub_kernel(x_ptr, out_ptr, num_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row * num_cols
    # Load full row in tiles to find max
    cols = tl.arange(0, BLOCK)
    mask = cols < num_cols
    x = tl.load(base + cols, mask=mask, other=float('-inf'))
    x_max = tl.max(x, axis=0)
    exp = tl.exp(x - x_max)
    exp = tl.where(mask, exp, 0.0)
    total = tl.sum(exp, axis=0)
    result = exp / total - 0.5
    tl.store(out_ptr + row * num_cols + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        num_cols = x.shape[1]
        BLOCK = triton.next_power_of_2(num_cols)
        grid = (x.shape[0],)
        _softmax_sub_kernel[grid](x, out, num_cols, BLOCK=BLOCK)
        return out
