import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_nansum_kernel(x_ptr, out_ptr, k, height, width, batch,
                        BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    b = tl.program_id(2)
    h_off = row * BLOCK_H + tl.arange(0, BLOCK_H)
    w_off = col * BLOCK_W + tl.arange(0, BLOCK_W)
    h_mask = h_off < height
    w_mask = w_off < width
    mask = h_mask[:, None] & w_mask[None, :]
    base = b * height * width
    vals = tl.load(x_ptr + base + h_off[:, None] * width + w_off[None, :],
                   mask=mask, other=0.0)
    # triu with diagonal k: keep where (w - h) >= k
    keep = (w_off[None, :] - h_off[:, None]) >= k
    vals = tl.where(keep & mask, vals, 0.0)
    total = tl.sum(vals, axis=1)
    tl.store(out_ptr + b * height + h_off, total, mask=h_mask)


class ModelNew(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        width = shape[-1]
        height = shape[-2]
        batch = x.numel() // (height * width)
        out = torch.empty(shape[:-1], dtype=x.dtype, device=x.device)
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (height // BLOCK_H + (1 if height % BLOCK_H else 0),
                width // BLOCK_W + (1 if width % BLOCK_W else 0),
                batch)
        _triu_nansum_kernel[grid](x, out, self.k, height, width, batch,
                                  BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
