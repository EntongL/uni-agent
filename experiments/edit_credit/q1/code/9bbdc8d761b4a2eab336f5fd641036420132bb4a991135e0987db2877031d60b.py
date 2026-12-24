import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_gather_kernel(
    x_ptr, y_ptr,
    B, C, H, W,
    r, s,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # y[b, c, h, w] = x[b, c*r*s + (h % r)*s + (w % s), h // r, w // s]
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    pid_w = tl.program_id(3)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    hq = h_off // r
    wq = w_off // s
    hr = h_off % r
    wr = w_off % s

    ch = pid_c * (r * s) + hr[:, None] * s + wr[None, :]
    src = x_ptr + pid_b * (C * H * W) + ch * (H * W) + hq[:, None] * W + wq[None, :]
    vals = tl.load(src)

    dst = y_ptr + pid_b * (C * H * r * W * s) + pid_c * (H * r * W * s) \
        + h_off[:, None] * (W * s) + w_off[None, :]
    tl.store(dst, vals)


@triton.jit
def _channel_sum_kernel(
    y_ptr, out_ptr,
    C, H, W,
    r, s,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # out[b, 0, h, w] = sum_c y[b, c, h, w]  (float64 accumulation)
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    base = y_ptr + pid_b * (C * H * r * W * s) + h_off[:, None] * (W * s) + w_off[None, :]
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float64)
    for c in range(C):
        vals = tl.load(base + c * (H * r * W * s)).to(tl.float64)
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
        dev = x.device
        y = torch.empty((B, C, H * r, W * s), dtype=x.dtype, device=dev)
        out = torch.empty((B, 1, H * r, W * s), dtype=torch.float64, device=dev)

        BH, BW = 16, 16
        _pixelshuffle_gather_kernel[(B, C, triton.cdiv(H * r, BH), triton.cdiv(W * s, BW))](
            x, y, B, C, H, W, r, s, BLOCK_H=BH, BLOCK_W=BW,
        )
        _channel_sum_kernel[(B, triton.cdiv(H * r, BH), triton.cdiv(W * s, BW))](
            y, out, C, H, W, r, s, BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
