import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pixelshuffle_sum_kernel(
    x_ptr, out_ptr,
    C, H, W,
    r, s,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # out[b, 0, h, w] = sum_c y[b, c, h, w]
    #   where y[b, c, h, w] = x[b, c*r*s + (h % r)*s + (w % s), h // r, w // s]
    # The channel index c*r*s + (h % r)*s + (w % s) ranges over 0..C-1 exactly once,
    # so out[b,0,h,w] = sum over all input channels of x[b, ch, h//r, w//s].
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)

    hq = h_off // r
    wq = w_off // s
    hr = h_off % r
    wr = w_off % s

    # per-element channel offset within the r*s block: (h % r)*s + (w % s)
    ch_off = hr[:, None] * s + wr[None, :]
    # per-element spatial offset: (h//r)*W + (w//s)
    sp_off = hq[:, None] * W + wq[None, :]

    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float64)
    for c in range(C):
        ch = c * (r * s) + ch_off
        src = x_ptr + pid_b * (C * H * W) + ch * (H * W) + sp_off
        vals = tl.load(src)
        acc += vals.to(tl.float64)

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
        out = torch.empty((B, 1, H * r, W * s), dtype=torch.float64, device=dev)

        BH, BW = 16, 16
        _pixelshuffle_sum_kernel[(B, triton.cdiv(H * r, BH), triton.cdiv(W * s, BW))](
            x, out, C, H, W, r, s, BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
