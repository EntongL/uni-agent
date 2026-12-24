import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_argmax_one_hot_kernel(
    x_ptr, out_ptr,
    input_dim, output_dim,
    height, width,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    # x layout: [batch, input_dim, height, width]
    base = x_ptr + batch * input_dim * height * width
    # argmax over dim=1 (input_dim), after relu
    # For each (h, w) position, find argmax over input_dim of relu(x)
    # relu: max(x, 0). argmax of relu(x) over input_dim.
    # We process one (h, w) per program? That's height*width programs per batch.
    # Instead, loop over (h,w) positions within a program.
    # Simpler: one program per (batch, h, w).
    h = tl.program_id(1)
    w = tl.program_id(2)

    # load the input_dim values for this (h, w)
    # x[b, d, h, w] = base[d * height * width + h * width + w]
    offs = tl.arange(0, BLOCK)
    mask = offs < input_dim
    vals = tl.load(base + offs * (height * width) + h * width + w,
                   mask=mask, other=float('-inf'))
    vals = tl.maximum(vals, 0.0)
    max_val = tl.max(vals, axis=0)
    # argmax: first index where vals == max_val
    eq = (vals == max_val) & mask
    idx = tl.min(tl.where(eq, offs, input_dim), axis=0)

    # condition: idx < input_dim // 2
    half = input_dim // 2
    cond = idx < half  # scalar bool

    # one_hot: out[b, c, h, w] for c in [0, output_dim)
    # out layout: [batch, output_dim, height, width]
    out_base = out_ptr + batch * output_dim * height * width + h * width + w
    c_offs = tl.arange(0, BLOCK)
    c_mask = c_offs < output_dim
    # one_hot value: 1 if c == idx and cond else 0
    result = tl.where(c_offs == idx, 1, 0)
    result = tl.where(cond, result, 0)
    tl.store(out_base + c_offs * (height * width), result, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, x):
        batch, input_dim, height, width = x.shape
        out = torch.empty((batch, self.output_dim, height, width),
                          dtype=torch.long, device=x.device)
        BLOCK = 128
        grid = (batch, height, width)
        _relu_argmax_one_hot_kernel[grid](
            x, out,
            input_dim, self.output_dim,
            height, width,
            BLOCK=BLOCK,
        )
        return out
