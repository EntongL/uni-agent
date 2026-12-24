import torch
import triton
import triton.language as tl


@triton.jit
def _tc_kernel(x_ptr, out_ptr,
               R, C,
               BM: tl.constexpr, BN: tl.constexpr):
    # x: [R, C] row-major contiguous (R=dim1 size, C=dim2 size).
    # ref: out = cumsum(transpose(x), dim=1)  ->  out[j, j'] = sum_{k=0..j'} x[k, j]
    #
    # Each program owns rows j in [p0, p0+BM).  For every row j it loads the full
    # column  x[:, j]  and forms the running prefix over rows k:
    #     out[j, j'] = sum_{k=0..j'} x[k, j].
    #
    # Every 2D tile is [BN, BN] and every broadcast operand is 1-D, so every
    # elementwise op is shape-consistent by construction (no [BM,1]x[1,BN], no
    # diagonal, no cross-row contamination).  x[k, j] loads are contiguous in j.
    p0 = tl.program_id(0) * BM
    row = p0 + tl.arange(0, BM)
    mrow = row < R
    jprime = tl.arange(0, BN)

    for j0 in range(0, C, BN):
        jcol = j0 + tl.arange(0, BN)
        mc = jcol < C

        S = tl.zeros((BN, BN), dtype=x_ptr.dtype.element_ty)
        for k0 in range(0, R, BN):
            k = k0 + tl.arange(0, BN)
            mkk = (k < R)[:, None] & mrow[None, :]
            vals = tl.load(x_ptr + k[:, None] * C + jcol[None, :], mask=mkk, other=0.0)
            S += vals

        # S[k0 + kk, jcol + jj] = x[k0 + kk, jcol + jj].  Prefix over rows:
        #   out[j0 + jj, jcol + jj] = sum_{k=0..j0 + jj} x[k, jcol + jj]
        #   = sum_{kk=0..jj} S[kk, jj] + (k0>0: sum_{kk<jj} S[kk, jj])
        #   = sum_{kk<=jj} S[kk, jj]   (kk<=jj iff k<=j0+jj, uniform in jcol)
        mask = (k <= j0 + jprime)[:, None] & mc[None, :]
        res = tl.sum(tl.where(mask, S, 0.0), axis=0)

        tl.store(out_ptr + jcol[:, None] * C + jprime[None, :], res,
                 mask=mc[:, None] & mc[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, dim1, dim2):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, x):
        x = x.contiguous()
        R, C = x.shape[0], x.shape[1]
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)
        BM = 16
        BN = 16
        grid = (triton.cdiv(R, BM),)
        _tc_kernel[grid](x, out, R, C, BM=BM, BN=BN)
        return out
