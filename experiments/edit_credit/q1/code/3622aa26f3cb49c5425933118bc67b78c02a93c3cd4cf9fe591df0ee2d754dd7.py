import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_c(x1_ptr, x2_ptr, out_ptr, D, dim1, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    x1m = n[None, :] * D + m[:, None]
    x2m = n[None, :] * (D - dim1) + (m[:, None] - dim1)
    x1v = tl.load(x1_ptr + x1m)
    x2v = tl.load(x2_ptr + x2m)
    val = tl.where(m[:, None] < dim1, x1v, x2v)
    tl.store(out_ptr + m[:, None] * 1 + n[None, :] * D, val)


@triton.jit
def _cat_t_f(x1_ptr, x2_ptr, out_ptr, B, dim1, dim2, D, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    m0 = tl.sum(m[:, None])
    n0 = tl.sum(n[None, :])
    m2r = n0 + (m - n0)[:, None]
    n2r = m0 + (n - m0)[None, :]
    x1c = m2r < dim1
    in1 = x1c & (n2r < B)
    in2 = (m2r >= dim1) & (n2r < B)
    c1 = n2r * D + m2r
    c2 = n2r * dim2 + (m2r - dim1)
    c1s = tl.where(in1, c1, 0)
    c2s = tl.where(in2, c2, 0)
    v1 = tl.load(x1_ptr + c1s, mask=in1, other=0)
    v2 = tl.load(x2_ptr + c2s, mask=in2, other=0)
    val = tl.where(x1c, v1, v2)
    orow = tl.where(in1, c1, 0) + tl.where(in2, c2, 0)
    omask = in1 | in2
    tl.store(out_ptr + orow, val, mask=omask)


def _npow2(x):
    r = 1
    while r < x:
        r *= 2
    return r


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        B = x1.shape[0]
        dim1 = self.dim1
        dim2 = self.dim2
        D = dim1 + dim2
        c = x1.is_contiguous() and x2.is_contiguous()
        if self.cat_dim != 1 or (not c) or (not (B == _npow2(B))) or (not (D == _npow2(D))):
            return torch.t(torch.cat((x1, x2), dim=self.cat_dim))
        out = torch.empty((D, B), device=x1.device, dtype=x1.dtype)
        if (D == _npow2(D)) and (B == _npow2(B)):
            grid = (1, 1)
            _cat_t_c[grid](x1, x2, out, D, dim1, D, B)
        else:
            BM = _npow2(D)
            BN = _npow2(B)
            grid = (triton.cdiv(D, BM), triton.cdiv(B, BN))
            _cat_t_f[grid](x1, x2, out, B, dim1, dim2, D, BM, BN)
        return out
