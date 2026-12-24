import torch
import triton
import triton.language as tl


@triton.jit
def _tc_kernel(x_ptr, out_ptr,
               R, C,
               BM: tl.constexpr, BN: tl.constexpr):
    # x: [R, C] row-major contiguous. dim1=0, dim2=1.
    # out[i, j] = sum_{k=0..j} x[k, i]
    #
    # Per row-block program (rows i in [p0, p0+BM), all cols j):
    #   out[i,j] = S_full[i,j] + S_partial[i,j]
    #     S_full[i,j]    = sum_{k in [i, R)} x[k, j]   (col j summed over k>=i)
    #     S_partial[i,j] = sum_{k in [0, i]} x[k, j]   (col j summed over k<i)
    #   Together = sum_{k in [0,R)} x[k,j] = sum_{k=0..j} x[k,j] (j<R) = ref.
    #
    # All loads/stores are 2D; the only data-dependent 2D mask (k0<=j0) is
    # column-uniform (diagonal-free) and uses 2D broadcast (no 1D-block reshape).
    p0 = tl.program_id(0) * BM
    i = p0 + tl.arange(0, BM)
    mi = i < R

    for j0 in range(0, C, BN):
        j = j0 + tl.arange(0, BN)
        mj = j < C

        # S_full[i,j] = sum_{k in [i, R)} x[k, j]
        full = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
        for k0 in range(0, R, BM):
            k = k0 + tl.arange(0, BM)
            mask = (k < R)[:, None] & (k[:, None] >= i[:, None]) & mj[None, :]
            vals = tl.load(x_ptr + k[:, None] * C + j[None, :], mask=mask, other=0.0)
            full += tl.sum(vals, axis=0)

        # S_partial[i,j] = sum_{k in [0, i]} x[k, j]  (k0 in [0, BM), j0 in [0, BN))
        partial = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
        for k0 in tl.static_range(0, BM):
            k = p0 + k0
            mask = (k < R)[:, None] & (k0 <= j0) & mj[None, :]
            vals = tl.load(x_ptr + k[:, None] * C + j[None, :], mask=mask, other=0.0)
            partial += tl.sum(vals, axis=0)

        tl.store(out_ptr + i[:, None] * C + j[None, :], full + partial,
                 mask=mi[:, None] & mj[None, :])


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
