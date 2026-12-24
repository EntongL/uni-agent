import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_mul_kernel(x_ptr, out_ptr, scaling_factor,
                    H, W,
                    C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_bh = tl.program_id(0)
    pid_w = tl.program_id(1)

    xbase = x_ptr + pid_bh * C * H * W
    obase = out_ptr + pid_bh * C * H * W
    w_off = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    h_off = tl.arange(0, BLOCK_H)
    mask_h = h_off < H
    mask_w = w_off < W
    mask = mask_h[:, None] & mask_w[None, :]

    cmax = tl.full((BLOCK_H, BLOCK_W), float('-inf'), dtype=x_ptr.dtype.element_ty)
    for c in tl.static_range(C):
        off = xbase + c * H * W + h_off[:, None] * W + w_off[None, :]
        v = tl.load(off, mask=mask)
        cmax = tl.maximum(cmax, v)

    off = h_off[:, None] * W + w_off[None, :]
    for c in tl.static_range(C):
        src = xbase + c * H * W + off
        v = tl.load(src, mask=mask)
        res = v * scaling_factor * cmax
        dst = obase + c * H * W + off
        tl.store(dst, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dims, scaling_factor):
        super().__init__()
        self.dims = dims
        self.scaling_factor = scaling_factor

    def forward(self, x):
        if self.dims != 1 or x.dim() != 4:
            x_max, _ = torch.max(x, dim=self.dims, keepdim=True)
            return torch.multiply(torch.multiply(x, self.scaling_factor), x_max)

        B, C, H, W = x.shape
        out = torch.empty_like(x)
        BLOCK_H = 16
        BLOCK_W = 64
        grid = (B * triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _max_mul_kernel[grid](x, out, self.scaling_factor, H, W,
                              C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
