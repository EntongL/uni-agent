import torch
import triton
import triton.language as tl


@triton.jit
def _scan_kernel(x_ptr, out_ptr, R, C, BK: tl.constexpr, BI: tl.constexpr):
    # reference: out = cumsum(transpose(x,0,1), dim=1)
    #   T = x^T has shape (C, R);  out[k, i] = sum_{j=0..k} x[i, j]
    # Program (pk, pi) handles a BK x BI tile of the (k,i) output plane:
    #   v[k, i] = x[i, k]  (x row i, col k),  out[k, i] = cumsum over k of v
    pk = tl.program_id(0)
    pi = tl.program_id(1)
    ks = pk * BK + tl.arange(0, BK)
    is_ = pi * BI + tl.arange(0, BI)
    km = ks < R
    im = is_ < C
    m = km[:, None] & im[None, :]
    x_idx = is_[None, :] * C + ks[:, None]      # v[k, i] = x[i, k]
    v = tl.load(x_ptr + x_idx, mask=m, other=0.0)
    o = tl.cumsum(v, axis=1)                    # prefix over k, per col i
    out_idx = ks[:, None] * C + is_[None, :]    # out[k, i], row k contiguous
    tl.store(out_ptr + out_idx, o, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[self.dim1]
        C = x.shape[self.dim2]
        out = torch.empty((R, C), device=x.device, dtype=x.dtype)
        BK = 32
        BI = 32
        _scan_kernel[(triton.cdiv(R, BK), triton.cdiv(C, BI))](x, out, R, C, BK, BI)
        return out
