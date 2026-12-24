import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                 batch, channels, height, width,
                                 BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # total elements = batch * channels * height * width
    total = batch * channels * height * width
    # each program handles a tile of BLOCK elements
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    # linear index -> (b, c, h, w)
    w = offs % width
    h = (offs // width) % height
    c = (offs // (width * height)) % channels
    b = offs // (width * height * channels)
    x_val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y_val = tl.load(y_ptr + offs, mask=mask, other=0.0)
    # grid_x = h (indexing="ij" over arange(height), arange(width))
    # grid_y = w
    out_val = tl.maximum(y_val + w, x_val + h)
    tl.store(out_ptr + offs, out_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        batch, channels, height, width = x.shape
        out = torch.empty_like(x)
        total = batch * channels * height * width
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _meshgrid_arange_relu_kernel[grid](
            x, y, out, batch, channels, height, width,
            BLOCK=BLOCK,
        )
        return out
