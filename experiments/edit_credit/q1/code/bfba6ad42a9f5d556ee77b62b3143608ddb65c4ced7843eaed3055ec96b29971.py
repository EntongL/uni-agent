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
    BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    h = tl.program_id(2)
    w = tl.program_id(3)

    cols = w * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < W_OUT

    src_h = h - pad_top
    src_w = cols - pad_left
    in_bounds = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)

    load_mask = in_bounds & col_mask
    x_base = x_ptr + b * stride_ib + c * stride_ic + src_h * stride_ih
    x_val = tl.load(x_base + src_w * stride_iw, mask=load_mask, other=0.0)

    sign_val = tl.where(x_val > 0, 1.0, tl.where(x_val < 0, -1.0, 0.0))
    sign_val = tl.where(load_mask, sign_val, 0.0)

    out_base = out_ptr + b * stride_ob + c * stride_oc + h * stride_oh
    tl.store(out_base + cols * stride_ow, sign_val, mask=col_mask)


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

        BLOCK_W = 32
        grid = (B, C, H_OUT, triton.cdiv(W_OUT, BLOCK_W))
        _pad_sign_kernel[grid](
            x, out,
            B, C, H, W,
            pad_top, pad_bottom, pad_left, pad_right,
            H_OUT, W_OUT,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            BLOCK_W=BLOCK_W,
        )
        return out
