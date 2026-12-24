import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_where_kernel(cond_ptr, x_ptr, out_ptr, diag_val, N, L, BLK: tl.constexpr):
    # One program handles BLK diagonal positions.  For output index i in [0, L):
    #   diag_i = x[i, i]
    #   result_i = diag_i if cond_i else diag_val   (== torch.where(cond, diag, diag_val))
    start = tl.program_id(0) * BLK
    offs = start + tl.arange(0, BLK)
    m = offs < L
    cond = tl.load(cond_ptr + offs, mask=m, other=0).to(tl.int32)
    diag = tl.load(x_ptr + offs * (N + 1), mask=m, other=0.0)
    val = tl.where(cond != 0, diag, tl.full((BLK,), diag_val, dtype=diag.dtype))
    tl.store(out_ptr + offs, val, mask=m)


class ModelNew(nn.Module):
    def __init__(self, diag_dim, diag_val):
        super().__init__()
        self.diag_val = diag_val
        self.diag_dim = diag_dim

    def forward(self, condition, x):
        # x is the square matrix; its diagonal length is the diag_dim init arg.
        L = self.diag_dim
        x2d = x.reshape(L, L)
        out = torch.empty((L,), dtype=x2d.dtype, device=x2d.device)
        BLK = 64
        grid = (triton.cdiv(L, BLK),)
        _diag_where_kernel[grid](condition, x2d, out, float(self.diag_val), L, L, BLK=BLK)
        return out
