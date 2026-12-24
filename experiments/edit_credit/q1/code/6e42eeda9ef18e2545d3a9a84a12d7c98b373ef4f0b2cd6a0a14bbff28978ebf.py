import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_dim1_kernel(X, OUT, L, C, BC: tl.constexpr, BL: tl.constexpr):
    # out[b*L + l] = mean over c of X[b, c, l]; X[b,c,l] flat = (b*C+c)*L + l
    b = tl.program_id(0)
    l0 = tl.program_id(1)

    c_off = tl.arange(0, BC)
    l_off = l0 * BL + tl.arange(0, BL)
    cmask = c_off < C
    lmask = l_off < L

    ptr = X + b * C * L + c_off[:, None] * L + l_off[None, :]
    mask = cmask[:, None] & lmask[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    n = tl.sum(mask.to(x.dtype), axis=0)
    mean = s / n

    optr = OUT + b * L + l_off
    tl.store(optr, mean, mask=lmask)


@triton.jit
def _flatten_mean_dim0_kernel(X, OUT, C, L, B, BC: tl.constexpr, BL: tl.constexpr):
    # out[c*L + l] = mean over b of X[b, c, l]
    c = tl.program_id(0)
    l0 = tl.program_id(1)

    b_off = tl.arange(0, BC)
    l_off = l0 * BL + tl.arange(0, BL)
    bmask = b_off < B
    lmask = l_off < L

    ptr = X + (b_off[:, None] * C + c) * L + l_off[None, :]
    mask = bmask[:, None] & lmask[None, :]
    x = tl.load(ptr, mask=mask, other=0.0)
    s = tl.sum(x, axis=0)
    n = tl.sum(mask.to(x.dtype), axis=0)
    mean = s / n

    optr = OUT + c * L + l_off
    tl.store(optr, mean, mask=lmask)


@triton.jit
def _flatten_mean_dim2_kernel(X, OUT, B, C, L, BL: tl.constexpr):
    # out[b*C + c] = mean over l of X[b, c, l]
    b = tl.program_id(0)
    c = tl.program_id(1)
    base = X + (b * C + c) * L
    acc = 0.0
    cnt = 0
    for l0 in range(0, L, BL):
        l_off = l0 + tl.arange(0, BL)
        lmask = l_off < L
        x = tl.load(base + l_off, mask=lmask, other=0.0)
        acc += tl.sum(x)
        cnt += tl.sum(lmask.to(x.dtype))
    res = acc / cnt
    tl.store(OUT + b * C + c, res)


class ModelNew(nn.Module):
    def __init__(self, mean_dim):
        super().__init__()
        self.mean = nn.Parameter(torch.tensor(0.0))
        self.mean_dim = mean_dim

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        L = H * W
        mean_dim = self.mean_dim
        BL = max(16, triton.next_power_of_2(L))
        BC = max(16, triton.next_power_of_2(max(C, B)))

        if mean_dim == 1:
            out = torch.empty((B, L), device=x.device, dtype=x.dtype)
            grid = (B, triton.cdiv(L, BL))
            _flatten_mean_dim1_kernel[grid](x, out, L, C, BC=BC, BL=BL)
        elif mean_dim == 0:
            out = torch.empty((C, L), device=x.device, dtype=x.dtype)
            grid = (C, triton.cdiv(L, BL))
            _flatten_mean_dim0_kernel[grid](x, out, C, L, B, BC=BC, BL=BL)
        else:
            out = torch.empty((B, C), device=x.device, dtype=x.dtype)
            grid = (B, C)
            _flatten_mean_dim2_kernel[grid](x, out, B, C, L, BL=BL)

        return out + self.mean
