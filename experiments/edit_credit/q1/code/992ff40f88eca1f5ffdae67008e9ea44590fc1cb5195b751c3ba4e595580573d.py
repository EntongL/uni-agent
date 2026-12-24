import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_rsqrt_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    kh, kw, Hp, Wp,
    EPS,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    # pid enumerates (b, f) where f in [0, C*kh*kw)
    fCkhkw = C * kh * kw
    b = pid // fCkhkw
    f = pid % fCkhkw
    c = f // (kh * kw)
    rem = f % (kh * kw)
    i = rem // kw
    j = rem % kw

    # x[b,c,h,w] offset = ((b*C + c)*H + h)*W + w
    # element[rb,cb] = x[b,c, rb*kh+i, cb*kw+j]
    #   = base + rb*(kh*W) + cb*kw  where base = ((b*C+c)*H + i)*W + j
    base = ((b * C + c) * H + i) * W + j
    rb_stride = kh * W
    cb_stride = kw

    cb_off = tl.arange(0, BC)
    acc = tl.zeros((BC,), dtype=x_ptr.dtype.element_ty)
    cb_mask = cb_off < Wp

    rb0 = 0
    while rb0 < Hp:
        rb_i = rb0 + tl.arange(0, BR)
        rbv = rb_i < Hp
        # 2D tile [BR, BC]: value at [rb,cb]
        offs = base + rb_i[:, None] * rb_stride + cb_off[None, :] * cb_stride
        m2d = (rbv[:, None]) & (cb_mask[None, :])
        xv = tl.load(x_ptr + offs, mask=m2d, other=0.0)
        sq = xv * xv
        # sum over rb axis -> [BC]
        colsum = tl.sum(sq, 0)
        acc += colsum
        rb0 += BR

    total = tl.sum(acc, 0)
    val = tl.rsqrt(total + EPS)
    out_off = pid  # out shape (B, C*kh*kw, 1) -> contiguous index = b*fCkhkw + f = pid
    tl.store(out_ptr + out_off, val)


class ModelNew(nn.Module):
    def __init__(self, patch_size):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.patch_size
        Hp = H // kh
        Wp = W // kw
        fCkhkw = C * kh * kw
        L = Hp * Wp
        out = torch.empty((B, fCkhkw, 1), device=x.device, dtype=x.dtype)
        EPS = 1e-8
        BR = 32
        BC = max(triton.next_power_of_2(Wp), 1)
        grid = (B * fCkhkw,)
        _unfold_rsqrt_kernel[grid](
            x, out,
            B, C, H, W,
            kh, kw, Hp, Wp,
            EPS,
            BR=BR, BC=BC,
        )
        return out
