import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(X, Y, H, W, SH0, SH1, BLOCK_SIZE: tl.constexpr):
    # X, Y are contiguous 2D tensors of shape (H, W) sharing a single flat
    # address space.  A 2D torch.roll(x, shifts=(SH0, SH1), dims=(0, 1)) gives
    #   out[i][j] = x[(i - SH0) mod H][(j - SH1) mod W]
    # Flatten with base = i*W + j.  Wrap around both dims via modular index math.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = H * W
    mask = offs < total

    i = offs // W
    j = offs % W
    si = ((i - SH0) % H + H) % H
    sj = ((j - SH1) % W + W) % W
    src = si * W + sj

    val = tl.load(X + src, mask=mask)
    tl.store(Y + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        x = x.contiguous()
        sh0 = int(self.shift[0])
        sh1 = int(self.shift[1])
        out = torch.empty_like(x)
        if x.dim() == 2:
            H, W = x.shape
            total = H * W
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _roll_kernel[grid](x, out, H, W, sh0, sh1, BLOCK_SIZE=BLOCK_SIZE)
            return out
        if x.dim() == 3:
            B, H, W = x.shape
            # Flatten batch dim into a leading dim and roll each (B,H) x W plane.
            xf = x.reshape(B * H, W)
            of = out.reshape(B * H, W)
            total = xf.numel()
            BLOCK_SIZE = 256
            grid = (triton.cdiv(total, BLOCK_SIZE),)
            _roll_kernel[grid](xf, of, B * H, W, sh0, sh1, BLOCK_SIZE=BLOCK_SIZE)
            return out
        # Generic fallback: elementwise index math via torch (kept as last resort).
        return torch.roll(x, shifts=self.shift, dims=(0, 1))
