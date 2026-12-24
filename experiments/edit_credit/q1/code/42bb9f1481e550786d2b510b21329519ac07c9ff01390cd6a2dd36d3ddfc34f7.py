import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_reshape_kernel(x_ptr, out_ptr, height, width,
                         BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    batch = tl.program_id(0)
    h0 = tl.program_id(1) * BLOCK_H
    w0 = tl.program_id(2) * BLOCK_W
    h = h0 + tl.arange(0, BLOCK_H)
    w = w0 + tl.arange(0, BLOCK_W)
    h_mask = h < height
    w_mask = w < width
    mask = h_mask[:, None] & w_mask[None, :]
    x = tl.load(x_ptr + batch * height * width + h[:, None] * width + w[None, :],
                mask=mask, other=0.0)
    # keep upper triangle (row <= col), zero out lower
    result = tl.where(h[:, None] <= w[None, :], x, 0.0)
    # write directly into the final (batch, height*width) layout
    tl.store(out_ptr + batch * height * width + h[:, None] * width + w[None, :],
             result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        batch, height, width = x.shape
        out = torch.empty((batch, height * width), dtype=x.dtype,
                          device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (batch, (height + BLOCK_H - 1) // BLOCK_H,
                (width + BLOCK_W - 1) // BLOCK_W)
        _triu_reshape_kernel[grid](x, out, height, width,
                                   BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
