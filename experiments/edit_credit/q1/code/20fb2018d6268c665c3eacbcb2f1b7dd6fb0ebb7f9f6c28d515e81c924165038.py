import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    r,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    h_in = offs_h // r
    w_in = offs_w // r
    c1 = offs_h % r
    c0 = offs_w % r

    base = pid_b * C * H * W
    mask = (offs_h[:, None] < H * r) & (offs_w[None, :] < W * r)

    # PixelShuffle: out[b, c2*r*r + c1*r + c0, h_in*r+c1, w_in*r+c0] = x[b, c2*r*r + c1*r + c0, h_in, w_in]
    # Sum over dim=1 collapses c2 (C/(r*r) values). For each (c1,c0) the sum is over c2.
    C2 = C // (r * r)
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=x_ptr.dtype.element_ty)
    for c2 in tl.range(0, C2):
        ch = c2 * r * r + c1[:, None] * r + c0[None, :]
        ptr = x_ptr + base + ch * H * W + h_in[:, None] * W + w_in[None, :]
        val = tl.load(ptr, mask=mask, other=0.0)
        acc += val

    optr = out_ptr + pid_b * (H * r) * (W * r) + offs_h[:, None] * (W * r) + offs_w[None, :]
    tl.store(optr, acc, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.r
        out = torch.empty((B, 1, H * r, W * r), device=x.device, dtype=x.dtype)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H * r, BLOCK_H), triton.cdiv(W * r, BLOCK_W))
        _pixelshuffle_sum_kernel[grid](
            x, out, B, C, H, W, r,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
