import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _einsum_erf_scale_kernel(x_ptr, out_ptr, scaling_factor,
                              batch, channels, height, width,
                              BLOCK: tl.constexpr):
    # x: [b, c, h, w]  ->  out: [b, h, w, c]
    # out[b, h, w, c] = erf(x[b, c, h, w]) * scaling_factor
    pid = tl.program_id(0)
    # total output elements = batch * height * width * channels
    total = batch * height * width * channels
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # decompose linear index over [b, h, w, c]
    c = offs % channels
    hw = offs // channels
    w = hw % width
    h = (hw // width) % height
    b = offs // (height * width * channels)
    # input index for x[b, c, h, w]
    in_idx = ((b * channels + c) * height + h) * width + w
    x = tl.load(x_ptr + in_idx, mask=mask, other=0.0)
    y = tl.math.erf(x) * scaling_factor
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim, scaling_factor):
        super().__init__()
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = x.contiguous()
        batch, channels, height, width = x.shape
        out = torch.empty((batch, height, width, channels),
                          dtype=x.dtype, device=x.device)
        total = batch * height * width * channels
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _einsum_erf_scale_kernel[grid](
            x, out, self.scaling_factor,
            batch, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
