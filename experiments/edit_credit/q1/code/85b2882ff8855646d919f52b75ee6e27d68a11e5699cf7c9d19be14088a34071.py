import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    pad_top, pad_bottom, pad_left, pad_right,
    H_OUT, W_OUT,
    OUT_STRIDE, OUT_BC,
    NPGM,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    base = x_ptr + pid * OUT_BC
    obase = out_ptr + pid * OUT_BC

    arh = tl.arange(0, BLOCK_H)
    arw = tl.arange(0, BLOCK_W)

    for e in tl.range(0, OUT_STRIDE, OUT_BC):
        h0 = e // W_OUT
        w0 = e - h0 * W_OUT

        oh = h0 + arh
        ow = w0 + arw
        row_off = oh * W_OUT + ow
        src_h = oh - pad_top
        src_w = ow - pad_left
        valid = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
        m = valid & (oh < H_OUT) & (ow < W_OUT)

        x_off = src_h * W + src_w
        x_val = tl.load(base + x_off, mask=m, other=0.0)
        sv = tl.where(x_val > 0, 1.0, tl.where(x_val < 0, -1.0, 0.0))
        sv = tl.where(m, sv, 0.0)
        tl.store(obase + row_off, sv, mask=m)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        B, C, H, W = x.shape
        pad_top, pad_bottom, pad_left, pad_right = self.value
        H_OUT = H + pad_top + pad_bottom
        W_OUT = W + pad_left + pad_right

        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

        BLOCK_H = 8
        BLOCK_W = 128
        NPGM = 256
        out_bc = H_OUT * W_OUT
        out_stride = B * C * out_bc

        grid = (NPGM,)
        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W,
            pad_top, pad_bottom, pad_left, pad_right,
            H_OUT, W_OUT,
            out_stride, out_bc,
            NPGM,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
        )
        return out
