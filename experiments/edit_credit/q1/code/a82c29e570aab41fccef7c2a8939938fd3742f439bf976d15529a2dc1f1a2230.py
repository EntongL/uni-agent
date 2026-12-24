import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    r, s,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W

    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    # output spatial coords (h, w) in [0, H*r) x [0, W*s)
    hq = h_off // r
    wq = w_off // s
    hr = h_off % r
    wr = w_off % s

    # x[b, c, hq, wq] base offset for this (b, hq, wq)
    base = x_ptr + pid_b * (C * H * W) + hq[:, None] * W + wq[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float64)
    for c in range(C):
        # channel index in x: c * r * s + hr * s + wr
        ch = c * (r * s) + hr[:, None] * s + wr[None, :]
        vals = tl.load(base + ch * (H * W)).to(tl.float64)
        acc += vals

    out_off = pid_b * (H * r * W * s) + h_off[:, None] * (W * s) + w_off[None, :]
    tl.store(out_ptr + out_off, acc)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor
        self.s = upscale_factor

    def forward(self, x):
        B, C, H, W = x.shape
        r = self.r
        s = self.s
        out = torch.empty((B, 1, H * r, W * s), dtype=torch.float64, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B, triton.cdiv(H * r, BLOCK_H), triton.cdiv(W * s, BLOCK_W))
        _pixelshuffle_sum_kernel[grid](
            x, out, B, C, H, W, r, s,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
