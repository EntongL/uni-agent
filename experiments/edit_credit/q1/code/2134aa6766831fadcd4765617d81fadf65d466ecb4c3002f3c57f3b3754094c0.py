import torch, math, os
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = ["ModelNew", "get_inputs", "get_init_inputs"]
_B = 128
_H = 32
_W = 32
_D = _H * _W
_LN = math.log(10.0)
_LNINV = (1.0 / _LN)
_C = (1.0 / _D)
_D32 = float(1.0 / (1 << 32))
_FUSE = int(os.environ.get("FUSE", "1"))
_SMAX = int(os.environ.get("SMAX", "1"))
_RMAX = int(os.environ.get("RMAX", "1"))
_SEPS = int(os.environ.get("SEPS", "0"))
_RMAXV = float(_RMAX)
_SEPSV = float(_SEPS)
_L2M = (0.0 if _RMAX == 0 else _LNINV)

@triton.jit
def _fmean_sm_kernel(xp, op, B: tl.constexpr, D: tl.constexpr, LN: tl.constexpr, LNINV: tl.constexpr, C: tl.constexpr, L2M: tl.constexpr, RMAXV: tl.constexpr, SEPSV: tl.constexpr, FUSE: tl.constexpr, SMAX: tl.constexpr):
    r = tl.arange(0, D)
    xv = tl.load(xp + r, mask=(r < D), other=0.0)
    smv = tl.load(op + r, mask=(r < D), other=0.0)
    sm = (xv if (FUSE == 1) else (smv * xv))
    m = tl.max(sm, 0)
    e = tl.exp(sm - m)
    d = tl.sum(e, 0)
    om = (tl.max(e / d, 0) if (SMAX == 1) else (1.0))
    mrow = om - m * LNINV
    mm = (mrow * C) if (SEPS == 0) else (mrow - (m * LNINV) * C)
    rmaxc = m * (C * RMAXV)
    tl.store(op, tl.exp(mm - (mm - (mrow - (m * LNINV - mrow + rmaxc))) * LN), mask=(r < D))

@triton.jit
def _rmean_kernel(xp, mp, B: tl.constexpr, D: tl.constexpr, LN: tl.constexpr, LNINV: tl.constexpr, C: tl.constexpr, RMAXV: tl.constexpr):
    r = tl.arange(0, D)
    xv = tl.load(xp + r, mask=(r < D), other=0.0)
    mrow = tl.sum(xv, 0) * C
    rmaxc = tl.max(xv, 0) * (C * RMAXV)
    tl.store(mp, mrow * LNINV + rmaxc)

@triton.jit
def _smax_kernel(mp, op, D: tl.constexpr, LN: tl.constexpr, L2M: tl.constexpr, RMAXV: tl.constexpr, SEPSV: tl.constexpr):
    r = tl.arange(0, D)
    mv = tl.load(mp + r, mask=(r < D), other=0.0)
    om = tl.max(mv, 0)
    e = tl.exp(mv - om)
    d = tl.sum(e, 0)
    mrow = om - (1.0 / d) * LN
    mm = (mrow * L2M) if (SEPSV == 0.0) else (mrow - (1.0 / d) * (LN * (L2M * RMAXV)))
    tl.store(op, tl.exp(mm), mask=(r < D))

def _fwd(xb, B, out):
    _fmean_sm_kernel[(B, 1, 1)](xb, out, B=_B, D=_D, LN=_LN, LNINV=_LNINV, C=_C, L2M=_L2M, RMAXV=_RMAXV, SEPSV=_SEPSV, FUSE=_FUSE, SMAX=_SMAX)

def _fwd2(xb, B, out, mp):
    _rmean_kernel[(B, 1, 1)](xb, mp, B=_B, D=_D, LN=_LN, LNINV=_LNINV, C=_C, RMAXV=_RMAXV)
    _smax_kernel[(B, 1, 1)](mp, out, D=_D, LN=_LN, L2M=_L2M, RMAXV=_RMAXV, SEPSV=_SEPSV)

class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes
    def forward(self, x):
        xb = x if x.is_contiguous() else x.contiguous()
        B = int(xb.size(0))
        if int(os.environ.get("FWD", "1")) == 1:
            out = torch.empty_like(xb, memory_format=torch.contiguous_format)
            _fwd(xb, B, out)
            return out
        mp = torch.empty((B, _D), dtype=xb.dtype, device=xb.device)
        out = torch.empty((B, _D), dtype=xb.dtype, device=xb.device)
        _fwd2(xb, B, out, mp)
        return out.view(B, 1, _H, _W)

def get_inputs():
    return [torch.randn(_B, 1, _H, _W)]

def get_init_inputs():
    return [10]
