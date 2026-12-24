import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_clamp_kernel(x_ptr, out_ptr, height, width, min_clamp, INPUT_DIM: tl.constexpr):
    # Each program handles one (batch, height, width) row of length INPUT_DIM.
    row = tl.program_id(0)
    # x layout: (batch, input_dim, height, width)
    # row index maps to (batch, height, width)
    hw = height * width
    b = row // hw
    hw_idx = row % hw
    h = hw_idx // width
    w = hw_idx % width

    # offset for this row: b * INPUT_DIM * hw + h * width + w
    base = b * INPUT_DIM * hw + h * width + w
    offs = tl.arange(0, INPUT_DIM)
    ptrs = x_ptr + base + offs * hw
    x = tl.load(ptrs)
    x = x - tl.max(x, axis=0)
    exp = tl.exp(x)
    softmax = exp / tl.sum(exp, axis=0)
    result = tl.maximum(softmax, min_clamp)
    tl.store(out_ptr + base + offs * hw, result)


class ModelNew(nn.Module):
    def __init__(self, input_dim, min_clamp):
        super().__init__()
        self.input_dim = input_dim
        self.min_clamp = min_clamp

    def forward(self, x):
        out = torch.empty_like(x)
        batch, input_dim, height, width = x.shape
        grid = (batch * height * width,)
        _softmax_clamp_kernel[grid](
            x, out, height, width, self.min_clamp, INPUT_DIM=input_dim
        )
        return out
