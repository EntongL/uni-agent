import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mul_repeat_interleave_kernel(
    x_ptr,
    out_ptr,
    multiplier,
    R,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # out is x (after mul) repeated R times along the last (contiguous) dim.
    # For a flat output index o, the source element is o // R.
    src = offs // R
    xval = tl.load(x_ptr + src, mask=mask, other=0.0)
    out = xval * multiplier
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, repeat_times, multiplier):
        super().__init__()
        self.input_size = input_size
        self.repeat_times = repeat_times
        self.multiplier = multiplier

    def forward(self, x):
        R = self.repeat_times
        multiplier = self.multiplier
        shape = list(x.shape)
        shape[self.input_size] = shape[self.input_size] * R
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _mul_repeat_interleave_kernel[grid](
            x, out, multiplier, R, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
