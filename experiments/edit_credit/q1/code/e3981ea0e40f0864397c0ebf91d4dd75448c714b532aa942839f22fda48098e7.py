import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(Xp, Op, H, W, Hout, Wout, C, pt, pl, BH: tl.constexpr, BW: tl.constexpr):
    # One program per (b, c, h_tile, w_tile) handling a BH x BW output block.
    b = tl.program_id(0)
    c = tl.program_id(1)
    ht = tl.program_id(2)
    wt = tl.program_id(3)
    ho = ht * BH + tl.arange(0, BH)
    wo = wt * BW + tl.arange(0, BW)
    hmask = ho < Hout
    wmask = wo < Wout
    m2d = hmask[:, None] & wmask[None, :]
    xo = ho - pt
    yo = wo - pl
    inr = (xo[:, None] >= 0) & (xo[:, None] < H) & (yo[None, :] >= 0) & (yo[None, :] < W)
    inr = inr & m2d
    # Source (N, C, H, W) contiguous: index = ((b*C + c)*H + xo)*W + yo
    xoc = tl.where(inr, xo[:, None], 0)
    yoc = tl.where(inr, yo[None, :], 0)
    sidx = ((b * C + c) * H + xoc) * W + yoc
    v = tl.load(Xp + sidx, mask=inr, other=0.0)
    s = tl.where(v < 0.0, -1.0, tl.where(v > 0.0, 1.0, 0.0))
    # Output (N, C, Hout, Wout) contiguous: index = ((b*C + c)*Hout + ho)*Wout + wo
    oidx = ((b * C + c) * Hout + ho[:, None]) * Wout + wo[None, :]
    tl.store(Op + oidx, s, mask=m2d)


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
        BH = 16
        BW = 16
        grid = (N, C, triton.cdiv(Hout, BH), triton.cdiv(Wout, BW))
        _pad_sign_kernel[grid](x, out, H, W, Hout, Wout, C, pt, pl, BH=BH, BW=BW)
        return out


def get_inputs():
    return [torch.randn(32, 64, 128, 128)]


def get_init_inputs():
    return [(1, 2, 1, 2)]
