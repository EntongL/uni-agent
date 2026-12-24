import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_mean_dim1_kernel(X, OUT, B, L, C, BLOCK: tl.constexpr):
    # out[b*L + l] = mean over c of X[b, c, l]; X[b,c,l] flat = (b*C+c)*L + l
    row = tl.program_id(0)
    b = row // L
    offs = tl.arange(0, BLOCK)
    mask = offs < L
    acc = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
    cnt = 0
    for c in range(C):
        val = tl.load(X + (b * C + c) * L + offs, mask=mask, other=0.0)
        acc += val
        cnt += 1
    res = acc / cnt
    tl.store(OUT + row * L + offs, res, mask=mask)


@triton.jit
def _flatten_mean_dim0_kernel(X, OUT, C, L, B, BLOCK: tl.constexpr):
    # out[c*L + l] = mean over b of X[b, c, l]
    row = tl.program_id(0)
    c = row // L
    offs = tl.arange(0, BLOCK)
    mask = offs < L
    acc = tl.zeros([BLOCK], dtype=X.dtype.element_ty)
    cnt = 0
    for b in range(B):
        val = tl.load(X + (b * C + c) * L + offs, mask=mask, other=0.0)
        acc += val
        cnt += 1
    res = acc / cnt
    tl.store(OUT + row * L + offs, res, mask=mask)


@triton.jit
def _flatten_mean_dim2_kernel(X, OUT, B, C, L, BLOCK: tl.constexpr):
    # out[b*C + c] = mean over l of X[b, c, l]
    row = tl.program_id(0)
    b = row // C
    c = row % C
    acc = 0.0
    cnt = 0
    for l0 in range(0, L, BLOCK):
        offs = l0 + tl.arange(0, BLOCK)
        mask = offs < L
        val = tl.load(X + (b * C + c) * L + offs, mask=mask, other=0.0)
        acc += tl.sum(val)
        cnt += tl.sum(mask.to(val.dtype))
    res = acc / cnt
    tl.store(OUT + row, res)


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
        BLOCK = max(16, triton.next_power_of_2(L))

        if mean_dim == 1:
            out = torch.empty((B, L), device=x.device, dtype=x.dtype)
            _flatten_mean_dim1_kernel[(B * L,)](x, out, B, L, C, BLOCK=BLOCK)
        elif mean_dim == 0:
            out = torch.empty((C, L), device=x.device, dtype=x.dtype)
            _flatten_mean_dim0_kernel[(C * L,)](x, out, C, L, B, BLOCK=BLOCK)
        else:
            out = torch.empty((B, C), device=x.device, dtype=x.dtype)
            _flatten_mean_dim2_kernel[(B * C,)](x, out, B, C, L, BLOCK=BLOCK)

        return out + self.mean
