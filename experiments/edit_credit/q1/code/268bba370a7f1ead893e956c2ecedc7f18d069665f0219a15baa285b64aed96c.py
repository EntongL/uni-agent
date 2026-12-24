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
    stride_ob, stride_oc, stride_oh, stride_ow,
    stride_ib, stride_ic, stride_ih, stride_iw,
    NPGM,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nbc = B * C
    arw = tl.arange(0, BLOCK_W)

    for bc in range(pid, nbc, nprog):
        b = bc // C
        c = bc - b * C
        x_base = x_ptr + b * stride_ib + c * stride_ic
        o_base = out_ptr + b * stride_ob + c * stride_oc

        for h in range(0, H_OUT):
            src_h = h - pad_top
            row_in = (src_h >= 0) & (src_h < H)
            if row_in:
                x_row = x_base + src_h * stride_ih
                for w0 in range(0, W_OUT, BLOCK_W):
                    ow = w0 + arw
                    owm = ow < W_OUT
                    src_w = ow - pad_left
                    inb = (src_w >= 0) & (src_w < W) & owm
                    x_val = tl.load(x_row + src_w * stride_iw, mask=inb, other=0.0)
                    sv = tl.where(x_val > 0, 1.0, tl.where(x_val < 0, -1.0, 0.0))
                    sv = tl.where(inb, sv, 0.0)
                    tl.store(o_base + h * stride_oh + ow * stride_ow, sv, mask=owm)
            else:
                for w0 in range(0, W_OUT, BLOCK_W):
                    ow = w0 + arw
                    owm = ow < W_OUT
                    tl.store(o_base + h * stride_oh + ow * stride_ow, 0.0, mask=owm)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        B, C, H, W = x.shape
        # F.pad mapping for a 4D input: value = (top, bottom, left, right)
        pad_top, pad_bottom, pad_left, pad_right = self.value
        H_OUT = H + pad_top + pad_bottom
        W_OUT = W + pad_left + pad_right

        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

        NPGM = 256
        BLOCK_W = 128
        _pad_sign_kernel[(NPGM,)](
            x, out,
            B, C, H, W,
            pad_top, pad_bottom, pad_left, pad_right,
            H_OUT, W_OUT,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            NPGM,
            BLOCK_W=BLOCK_W,
        )
        return out
