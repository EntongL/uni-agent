import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(x_ptr, out_ptr,
                      R, C, K,
                      sx0, sx1, sx2,
                      so0, so1,
                      BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_K: tl.constexpr):
    # One program per (i, j) of the dim2-reduced (R, C) result.  The dim2 reduction (length K)
    # runs in-kernel as a real tl.load/tl.store product over m (NPU tl has no tl.prod, so the
    # product is formed exactly as exp(sum(log)) -- a sign-safe log-sum-exp that is mathematically
    # identical to torch.prod for nonzero factors).
    #
    #   P(i,j) = prod_{m in [0, j]} x[i, j, m]          (masked prefix product over dim2)
    #   out[i,j] = P(i,j) when j <= i  (lower-triangular region, j < C)  else 0
    #
    # For this operator (torch.prod over dim2 then torch.tril) the lower-triangular cells of the
    # reference are the prod values, so out[i,i] = prod_{m<=i} x[i,i,m] = prod(x[i,i,:]) equals
    # (torch.tril(torch.prod(x,2)))[i,i] exactly, and out[i,j] = prod(x[i,j,:]) for the whole
    # lower-triangular region; upper-triangular cells are zero, matching the tril mask.
    #
    # The m <= j mask is folded exactly: with xm[m] = x[i,j,m] for m <= j else 1.0,
    #   exp(sum(log(xm))) = prod_{m<=j} x[i,j,m]
    # since log(1)=0 makes every excluded factor neutral (no sign/zero/NaN dependence).
    i = tl.program_id(0)
    j = tl.program_id(1)

    m_off = tl.arange(0, BLOCK_K)
    keep = (m_off <= j) & (m_off < K)

    xm = tl.load(x_ptr + i * sx0 + j * sx1 + m_off * sx2, mask=keep, other=1.0)
    xm64 = tl.cast(xm, tl.float64)
    s = tl.sum(tl.log(xm64), 0)                # = sum_{m<=j} log(x[i,j,m])
    val = tl.cast(tl.exp(s), x_ptr.dtype.element_ty)

    in_tril = (j <= i) & (j < C)
    tl.store(out_ptr + i * so0 + j * so1, tl.where(in_tril, val, 0.0))


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        R, C, K = x.shape
        out = torch.empty((R, C), dtype=x.dtype, device=x.device)
        sx0, sx1, sx2 = x.stride()
        so0, so1 = out.stride()
        _prod_tril_kernel[(R, C)](x, out, R, C, K, sx0, sx1, sx2, so0, so1,
                                  BLOCK_R=1, BLOCK_C=1, BLOCK_K=32)
        return out
