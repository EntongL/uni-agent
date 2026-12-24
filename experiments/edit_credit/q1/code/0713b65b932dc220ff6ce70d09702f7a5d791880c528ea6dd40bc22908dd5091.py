import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bytes_to_f32(b0, b1, b2, b3):
    # little-endian bytes -> uint32 -> bitcast float32.
    # Widen each byte to int32 before OR-ing so the result is a 32-bit value
    # (otherwise Triton infers an 8-bit result and the bitcast to float32 fails).
    u = (b0.to(tl.int32)) | \
        ((b1.to(tl.int32)) << 8) | \
        ((b2.to(tl.int32)) << 16) | \
        ((b3.to(tl.int32)) << 24)
    return u.to(tl.float32, bitcast=True)


@triton.jit
def _exp_view_as_real_kernel(Xp, Op, M, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # X is a contiguous complex64 buffer viewed as uint8 (M*8 bytes).
    # element e occupies bytes [8e .. 8e+7]: real float32 then imag float32.
    xbase = offs * 8
    re_in = _bytes_to_f32(
        tl.load(Xp + xbase + 0, mask=mask),
        tl.load(Xp + xbase + 1, mask=mask),
        tl.load(Xp + xbase + 2, mask=mask),
        tl.load(Xp + xbase + 3, mask=mask),
    )
    im_in = _bytes_to_f32(
        tl.load(Xp + xbase + 4, mask=mask),
        tl.load(Xp + xbase + 5, mask=mask),
        tl.load(Xp + xbase + 6, mask=mask),
        tl.load(Xp + xbase + 7, mask=mask),
    )

    # complex exp: exp(re + i*im) = exp(re) * (cos(im) + i*sin(im))
    mag = tl.exp(re_in)
    re_out = mag * tl.cos(im_in)
    im_out = mag * tl.sin(im_in)

    # Output float32, element e -> out[2e]=re_out, out[2e+1]=im_out.
    obase = offs * 2
    tl.store(Op + obase, re_out, mask=mask)
    tl.store(Op + obase + 1, im_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: complex64, shape (B, H, W)
        B, H, W = x.shape
        M = B * H * W

        # Faithful contiguous 1-D complex buffer, then view its bytes as uint8.
        xb = x.contiguous().view(-1).view(torch.uint8)

        out = torch.empty((M, 2), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xb, out, M, BLOCK_SIZE=BLOCK_SIZE)

        # reshape to (B, H, W, 2) to match torch.view_as_real output
        return out.view(B, H, W, 2)
