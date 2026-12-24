import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _f32_from_bytes(b0, b1, b2, b3):
    # little-endian: b0 is least-significant byte
    val = ((b0.to(tl.uint32)) << 0) | \
          ((b1.to(tl.uint32)) << 8) | \
          ((b2.to(tl.uint32)) << 16) | \
          ((b3.to(tl.uint32)) << 24)
    return val.to(tl.float32, bitcast=True)


@triton.jit
def _exp_view_as_real_kernel(Xp, Op,
                             M,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < M

    # X is complex64 viewed as a uint8 byte tensor. Each complex element
    # occupies 8 bytes: real float32 (bytes 0..3) then imag float32 (4..7).
    xbase = offs * 8

    # NOTE: use tl.where (not other=) to avoid the tl.load scalar-overload pitfall.
    re_in = _f32_from_bytes(
        tl.where(mask, tl.load(Xp + xbase + 0), 0.0),
        tl.where(mask, tl.load(Xp + xbase + 1), 0.0),
        tl.where(mask, tl.load(Xp + xbase + 2), 0.0),
        tl.where(mask, tl.load(Xp + xbase + 3), 0.0),
    )
    im_in = _f32_from_bytes(
        tl.where(mask, tl.load(Xp + xbase + 4), 0.0),
        tl.where(mask, tl.load(Xp + xbase + 5), 0.0),
        tl.where(mask, tl.load(Xp + xbase + 6), 0.0),
        tl.where(mask, tl.load(Xp + xbase + 7), 0.0),
    )

    # complex exp: exp(re + i*im) = exp(re) * (cos(im) + i*sin(im))
    mag = tl.exp(re_in)
    re_out = mag * tl.cos(im_in)
    im_out = mag * tl.sin(im_in)

    # Output float32, element e -> 2 contiguous floats: re_out, im_out.
    obase = offs * 8  # 2 floats * 4 bytes
    tl.store(Op + obase, re_out, mask=mask)
    tl.store(Op + obase + 4, im_out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # x: complex64, shape (B, H, W)
        B, H, W = x.shape
        M = B * H * W
        x = x.contiguous()

        # view complex64 memory as bytes so Triton sees a uint8 pointer
        xb = x.view(torch.uint8).reshape(M * 8)

        out = torch.empty((M, 2), dtype=torch.float32, device=x.device)

        BLOCK_SIZE = 256
        grid = (triton.cdiv(M, BLOCK_SIZE),)
        _exp_view_as_real_kernel[grid](xb, out, M, BLOCK_SIZE=BLOCK_SIZE)

        # reshape back to (B, H, W, 2) to match torch.view_as_real output
        out = out.view(B, H, W, 2)
        return out
