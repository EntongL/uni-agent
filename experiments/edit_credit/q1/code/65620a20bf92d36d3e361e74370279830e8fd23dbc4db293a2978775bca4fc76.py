import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _nearest_upsample_neg_kernel(
    in_ptr, out_ptr,
    C, Hin, Win, Hout, Wout,
    scale,
    BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_bc = tl.program_id(2)

    h_off = tl.arange(0, BLOCK_H)
    w_off = tl.arange(0, BLOCK_W)
    c_off = tl.arange(0, BLOCK_C)

    h_start = pid_h * BLOCK_H
    w_start = pid_w * BLOCK_W
    b = pid_bc // C
    c0 = (pid_bc % C) * BLOCK_C

    h = h_start + h_off
    w = w_start + w_off
    c = c0 + c_off

    # nearest: out index -> in index
    hi = (h.to(tl.int64) * (Hin / scale)).to(tl.int32)
    wi = (w.to(tl.int64) * (Win / scale)).to(tl.int32)

    in_mask = (h < Hout) & (w < Wout) & (c < C)
    in_idx = b * C * Hin * Win + c * (Hin * Win) + hi * Win + wi
    vals = tl.load(in_ptr + in_idx, mask=in_mask)

    out_idx = b * C * Hout * Wout + c * (Hout * Wout) + h * Wout + w
    tl.store(out_ptr + out_idx, -vals, mask=in_mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        scale = float(self.scale_factor)
        Hout = int(H * scale)
        Wout = int(W * scale)
        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)

        BLOCK_C = 4
        BLOCK_H = 8
        BLOCK_W = 8

        def cdiv(a, b):
            return (a + b - 1) // b

        grid = (cdiv(Hout, BLOCK_H), cdiv(Wout, BLOCK_W), B * C // BLOCK_C)
        _nearest_upsample_neg_kernel[grid](
            x, out, C, H, W, Hout, Wout, scale,
            BLOCK_C=BLOCK_C, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
