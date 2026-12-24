import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _knl(X, Out, r0, rows, R, R16: tl.constexpr, FP16: tl.constexpr):
    r = tl.program_id(0)
    o = r * R + tl.arange(0, R16)
    m = o < R
    f = tl.load(X + r * R + tl.arange(0, R16), mask=o < R, other=0.0)
    if FP16:
        F = f.to(tl.float32)
    else:
        F = f.to(tl.float64)
    AV = tl.abs(F)
    ISN = tl.isnan(F)
    PFIN = (AV < inf) & (~ISN)
    PNAN = ISN
    PINF = (AV == inf) & (~ISN)
    SFIN = tl.sum(tl.where(PFIN, F, 0.0))
    if FP16:
        sfin16 = SFIN.to(tl.float16)
        sfin32 = sfin16.to(tl.float32)
        finf32 = (tl.where(PFIN, f, 0.0).to(tl.float32).bitcast(tl.int32).to(tl.float32))
        snan32 = (tl.where(PNAN, f, 0.0).to(tl.float32).bitcast(tl.int32).to(tl.float32))
        ssum32 = sfin32 + (tl.sum(tl.where(PINF, finf32, 0.0)) + tl.sum(tl.where(PNAN, snan32, 0.0)))
        o32 = ssum32.to(tl.float16)
    else:
        f64 = f.to(tl.float64)
        finf64 = (tl.where(PFIN, f64, 0.0).bitcast(tl.int64).to(tl.float64))
        snan64 = (tl.where(PNAN, f64, 0.0).bitcast(tl.int64).to(tl.float64))
        ssum64 = SFIN + (tl.sum(tl.where(PINF, finf64, 0.0)) + tl.sum(tl.where(PNAN, snan64, 0.0)))
        o32 = ssum64.to(tl.float32)
    tl.store(Out + r, o32, mask=(r < rows))


class ModelNew(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        ax = self.axis
        if ax < 0:
            ax = ax + x.dim()
        shp = list(x.shape)
        R = int(shp[ax])
        rows = int(x.numel() // R) if R > 0 else 0
        if R == 1:
            return x.sum(dim=ax)
        if ax + 1 < R:
            r0 = int(torch.prod(torch.tensor(shp[:ax], dtype=torch.int64, device=x.device)).item()) if ax > 0 else 1
            R = int(torch.prod(torch.tensor(shp[ax:], dtype=torch.int64, device=x.device)).item())
        elif ax - 1 >= 0:
            r0 = int(torch.prod(torch.tensor(shp[:ax - 1], dtype=torch.int64, device=x.device)).item()) if ax - 1 > 0 else 1
            R = int(torch.prod(torch.tensor(shp[ax - 1:], dtype=torch.int64, device=x.device)).item())
        else:
            r0 = 1
            R = int(x.numel())
        rows = int(x.numel() // R)
        if not (x.is_contiguous() and x.is_cuda and (x.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)) and R >= 2 and R <= 65536 and rows > 0 and R % 16 == 0):
            return _ref_nansum(x, ax)
        fp16 = (x.dtype in (torch.float16, torch.bfloat16))
        R16 = triton.next_power_of_2(R)
        out32 = torch.empty((rows,), device=x.device, dtype=torch.float32)
        _knl[(rows,)](x, out32, r0, rows, R, R16=R16, FP16=fp16)
        odt = torch.float16 if fp16 else x.dtype
        out = out32.view(odt)
        return out.reshape(shp[:ax] + shp[ax + 1:])


def _ref_nansum(x, ax):
    st, _ = torch.sort(x, dim=ax)
    return torch.nansum(st, dim=ax)
