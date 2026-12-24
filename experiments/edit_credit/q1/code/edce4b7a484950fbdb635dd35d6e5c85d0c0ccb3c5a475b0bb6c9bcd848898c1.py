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
    BHp: tl.constexpr,
    BWp: tl.constexpr,
):
    pid = tl.program_id(0)
    fCkhkw = C * kh * kw
    b = pid // fCkhkw
    f = pid % fCkhkw
    c = f // (kh * kw)
    rem = f % (kh * kw)
    i = rem // kw
    j = rem % kw

    # element[rb,cb] = x[b,c, rb*kh+i, cb*kw+j]
    # x[b,c,h,w] flat offset = ((b*C + c)*H + h)*W + w
    base = ((b * C + c) * H + i) * W + j
    rb_stride = kh * W
    cb_stride = kw

    rb_i = tl.arange(0, BHp)
    cb_i = tl.arange(0, BWp)
    offs = base + rb_i[:, None] * rb_stride + cb_i[None, :] * cb_stride
    m2d = (rb_i < Hp)[:, None] & (cb_i < Wp)[None, :]
    xv = tl.load(x_ptr + offs, mask=m2d, other=0.0)
    sq = xv * xv
    total = tl.sum(sq, 0)
    total = tl.sum(total, 0)
    val = tl.rsqrt(total + EPS)
    tl.store(out_ptr + pid, val)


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
        out = torch.empty((B, fCkhkw, 1), device=x.device, dtype=x.dtype)
        EPS = 1e-8
        BHp = max(triton.next_power_of_2(Hp), 1)
        BWp = max(triton.next_power_of_2(Wp), 1)
        grid = (B * fCkhkw,)
        _unfold_rsqrt_kernel[grid](
            x, out,
            B, C, H, W,
            kh, kw, Hp, Wp,
            EPS,
            BHp=BHp, BWp=BWp,
        )
        return out
