import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    Xp, Op,
    N, C, H, W,
    NH, CW,
    Hout, Wout,
    pad_t, pad_b, pad_l, pad_r,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)

    Woff = offs % Wout
    tmp = offs // Wout
    Hoff = tmp % Hout
    tmp2 = tmp // Hout
    Coff = tmp2 % C
    Boff = tmp2 // C

    xo = Hoff - pad_t
    yo = Woff - pad_l
    valid = (xo >= 0) & (xo < H) & (yo >= 0) & (yo < W)

    src = (Boff * C + Coff) * (H * W) + xo * W + yo
    v = tl.load(Xp + src, mask=valid, other=0.0)
    s = tl.where(v < 0.0, -1.0, tl.where(v > 0.0, 1.0, 0.0))
    dst = ((Boff * C + Coff) * Hout + Hoff) * Wout + Woff
    tl.store(Op + dst, s, mask=offs < NH)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = tuple(int(v) for v in value)

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        x = x.contiguous()
        N, C, H, W = x.shape
        Hout = H + pad_t + pad_b
        Wout = W + pad_l + pad_r
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        NH = out.numel()
        BLK = 1024
        grid = (triton.cdiv(NH, BLK),)
        _pad_sign_kernel[grid](
            x, out, N, C, H, W, N * C, H * W, Hout, Wout,
            pad_t, pad_b, pad_l, pad_r, BLK=BLK,
        )
        return out


def get_inputs():
    return [torch.randn(32, 64, 128, 128)]


def get_init_inputs():
    return [(1, 2, 1, 2)]
