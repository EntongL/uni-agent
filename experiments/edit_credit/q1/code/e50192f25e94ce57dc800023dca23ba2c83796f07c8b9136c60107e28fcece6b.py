import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(x_ptr, out_ptr, B, C, H, W,
                      BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W

    h_off = h_start + tl.arange(0, BLOCK_H)
    w_off = w_start + tl.arange(0, BLOCK_W)

    h_mask = h_off < H
    w_mask = w_off < W
    mask2d = h_mask[:, None] & w_mask[None, :]

    base = x_ptr + pid_bc.to(tl.int64) * (H * W)
    offsets = h_off[:, None].to(tl.int64) * W + w_off[None, :]

    vals = tl.load(base + offsets, mask=mask2d, other=0.0)
    vals = tl.maximum(vals, 0.0)

    tri = (w_off[None, :] <= h_off[:, None]) & mask2d
    vals = tl.where(tri, vals, 0.0)

    out_base = out_ptr + pid_bc.to(tl.int64) * (H * W)
    tl.store(out_base + offsets, vals, mask=mask2d)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 4:
            B, C, H, W = x.shape
            BC = B * C
        else:
            # Fallback: treat as 2D [H, W]
            B = C = 1
            H, W = x.shape
            BC = 1

        BLOCK_H = 64
        BLOCK_W = 64
        grid = (triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W), BC)
        _relu_tril_kernel[grid](x, out, B, C, H, W,
                                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
