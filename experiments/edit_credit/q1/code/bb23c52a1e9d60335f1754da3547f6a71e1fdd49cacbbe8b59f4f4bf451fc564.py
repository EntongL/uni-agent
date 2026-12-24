import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_maximum_kernel(x_ptr, y_ptr, out_ptr,
                                      repeat_times, height_width,
                                      channels, batch_size,
                                      total_elements,
                                      BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_elements

    # out flat index -> (n, c, hw)
    # out shape: (batch, channels * repeat_times, height_width)
    cw = channels * repeat_times * height_width
    n = offs // cw
    rem = offs % cw
    c = rem // height_width
    hw = rem % height_width

    # x index: (n, c // repeat_times, hw)
    # x shape: (batch, channels, height_width)
    x_idx = (n * channels + c // repeat_times) * height_width + hw

    x_val = tl.load(x_ptr + x_idx, mask=mask, other=0)
    y_val = tl.load(y_ptr + offs, mask=mask, other=0)
    result = tl.maximum(x_val, y_val)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, repeat_times, dim):
        super().__init__()
        self.repeat_times = repeat_times
        self.dim = dim

    def forward(self, x, y):
        out = torch.empty(y.shape, dtype=y.dtype, device=y.device)
        batch_size = x.shape[0]
        channels = x.shape[1]
        height_width = x.shape[2] * x.shape[3]
        total_elements = y.numel()
        BLOCK = 8192
        grid = (triton.cdiv(total_elements, BLOCK),)
        _repeat_interleave_maximum_kernel[grid](
            x, y, out,
            self.repeat_times, height_width,
            channels, batch_size,
            total_elements,
            BLOCK=BLOCK)
        return out
