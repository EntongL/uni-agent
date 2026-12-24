import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
               C, L, M, eps,
               NCHUNK,
               BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    gbase = x_ptr + pid * C * L
    mean = 0.0
    var = 0.0
    for c in tl.range(0, NCHUNK):
        m = offs < (C * L - c * BLOCK_SIZE)
        x = tl.load(gbase + c * BLOCK_SIZE + offs, mask=m).to(tl.float32)
        mean += tl.sum(x)
        var += tl.sum(x * x)
    mean = mean / (C * L)
    var = var / (C * L) - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    wbase = w_ptr
    obase = out_ptr + pid * C * L
    for c in tl.range(0, NCHUNK):
        m = offs < (C * L - c * BLOCK_SIZE)
        xo = c * BLOCK_SIZE + offs
        x = tl.load(gbase + xo, mask=m).to(tl.float32)
        w = tl.load(wbase + xo, mask=m).to(tl.float32)
        b = tl.load(b_ptr + xo, mask=m).to(tl.float32)
        xn = (x - mean) * rstd
        res = xn * w + b
        tl.store(obase + xo, res.to(out_ptr.dtype.element_ty), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups=num_features, num_channels=num_features, eps=eps, affine=affine)

    def forward(self, x):
        B, C, H, W = x.shape
        M = B * H * W
        L = H * W
        out = torch.empty_like(x)
        BL = 1024
        nchunk = (C * L + BL - 1) // BL
        _gn_kernel[(M,)](x, self.group_norm.weight, self.group_norm.bias, out,
                         C, L, M, self.group_norm.eps, nchunk, BLOCK_SIZE=BL)
        return out
