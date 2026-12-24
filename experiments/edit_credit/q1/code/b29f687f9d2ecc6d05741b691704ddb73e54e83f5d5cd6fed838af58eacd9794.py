import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cumprod_dim0_col_kernel(X, Out, M, N, M_P2: tl.constexpr):
    col = tl.program_id(0)
    i = tl.arange(0, M_P2)
    j = tl.arange(0, M_P2)
    # load the column values x[j] (rows 0..M-1 of column `col`)
    xptr = X + j * N + col
    xmask = j < M
    x = tl.load(xptr, mask=xmask, other=1.0)
    # Build X2[i, j] = x[j] if (j <= i and j < M) else 1.0
    # Then out[i] = prod_j X2[i, j] = prod_{k<=i} x[k]  (cumprod along dim 0)
    cond = (j[None, :] <= i[:, None]) & (j[None, :] < M)
    X2 = tl.where(cond, x[None, :], 1.0)
    out = tl.prod(X2, axis=1)
    optr = Out + i * N + col
    tl.store(optr, out, mask=i < M)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.dim() == 1:
            M = x.shape[0]
            M_P2 = triton.next_power_of_2(max(M, 1))
            _cumprod_dim0_col_kernel[(1,)](x, out, M, 1, M_P2)
        else:
            M, N = x.shape[0], x.shape[1]
            M_P2 = triton.next_power_of_2(max(M, 1))
            _cumprod_dim0_col_kernel[(N,)](x, out, M, N, M_P2)
        return out
