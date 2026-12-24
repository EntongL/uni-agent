import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_fmod_kernel(
    x_ptr,
    out_ptr,
    shift_h,
    shift_w,
    modulus,
    stride_b,
    stride_c,
    stride_h,
    stride_w,
    H,
    W,
    C,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)  # linear index over B*C*H
    w_blk = tl.program_id(1)

    b = row // (C * H)
    rem = row % (C * H)
    c = rem // H
    h = rem % H

    w = w_blk * BLOCK + tl.arange(0, BLOCK)
    mask = w < W

    # torch.roll(x, shifts=(shift_h, shift_w), dims=(-2, -1)) wraps both axes
    src_h = (h - shift_h) % H
    src_w = (w - shift_w) % W

    src_off = b * stride_b + c * stride_c + src_h * stride_h + src_w * stride_w
    val = tl.load(x_ptr + src_off, mask=mask)
    # torch.fmod uses C fmod (truncated division). Integer division truncates
    # toward zero for signed ints, matching fmod sign behavior.
    q = (val.to(tl.float32) // modulus).to(tl.int32)
    val = val - q.to(tl.float32) * modulus

    dst_off = b * stride_b + c * stride_c + h * stride_h + w * stride_w
    tl.store(out_ptr + dst_off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift_amounts, modulus):
        super().__init__()
        self.shift_amounts = shift_amounts
        self.modulus = modulus

    def forward(self, x):
        out = torch.empty_like(x)
        B, C, H, W = x.shape
        BLOCK = 128
        grid = (B * C * H, triton.cdiv(W, BLOCK))
        _roll_fmod_kernel[grid](
            x,
            out,
            self.shift_amounts[0],
            self.shift_amounts[1],
            self.modulus,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            H,
            W,
            C,
            BLOCK=BLOCK,
        )
        return out
