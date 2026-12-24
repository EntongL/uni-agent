import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(Xp, Op, H, W, Hout, Wout, C, pt, pl, NH, BLK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLK + tl.arange(0, BLK)
    omask = offs < NH
    # Decompose flat output index over (N, C, Hout, Wout) contiguous.
    Woff = offs % Wout
    r1 = offs // Wout
    Hoff = r1 % Hout
    r2 = r1 // Hout
    Coff = r2 % C
    Boff = r2 // C
    xo = Hoff - pt
    yo = Woff - pl
    inr = (xo >= 0) & (xo < H) & (yo >= 0) & (yo < W) & omask
    # Clamp every source coordinate into [0, ...) so NO address is ever OOB.
    # (masked loads with OOB addresses can corrupt neighbours on some backends)
    xoc = tl.maximum(xo, 0)
    yoc = tl.maximum(yo, 0)
    boc = tl.minimum(Boff, C - 1)
    src = ((boc * C + Coff) * H + xoc) * W + yoc
    v = tl.load(Xp + src)
    # Zero out-of-region elements explicitly on the loaded value (no `other`).
    v = tl.where(inr, v, 0.0)
    s = tl.where(v < 0.0, -1.0, tl.where(v > 0.0, 1.0, 0.0))
    tl.store(Op + offs, s, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = tuple(int(v) for v in value)

    def forward(self, x):
        pt, pb, pl, pr = self.value
        x = x.contiguous()
        N, C, H, W = x.shape
        Hout = H + pt + pb
        Wout = W + pl + pr
        out = torch.empty((N, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BLK = 1024
        NH = out.numel()
        grid = (triton.cdiv(NH, BLK),)
        _pad_sign_kernel[grid](x, out, H, W, Hout, Wout, C, pt, pl, NH, BLK=BLK)
        return out


def get_inputs():
    return [torch.randn(32, 64, 128, 128)]


def get_init_inputs():
    return [(1, 2, 1, 2)]
