import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _amax_softmax_dim0_fused(X, OUT, M, N,
                             BLOCK_M: tl.constexpr):
    # Reference (dim==0):
    #   amax = amax(x, dim=0, keepdim=True)   # shape (1, N): amax[j] = max_i x[i, j]
    #   out  = softmax(amax, dim=0)           # softmax over the size-1 dim0 of (1, N)
    # Each program handles one column j: reduce max over M rows, then apply the
    # dim-0 (size R=1) softmax to the single kept element, storing OUT[0, j].
    j = tl.program_id(0)
    m_i = tl.arange(0, BLOCK_M)
    mrow = m_i < M
    xcol = tl.load(X + m_i * N + j, mask=mrow, other=float('-inf'))
    amax_j = tl.max(xcol, 0)              # scalar: max over reduction dim0
    # softmax over dim0 of the keepdim (1, N) tensor at column j. The reduction
    # axis (dim0) has extent R=1 here; express it as a 1-element vector so the
    # max/exp/sum/div softmax primitives operate on the kept amax value.
    r0 = tl.arange(0, 1)
    kept = tl.full((1,), amax_j, dtype=X.dtype.element_ty)
    smax = tl.max(kept, 0)
    e = tl.exp(kept - smax)
    ssum = tl.sum(e, 0)
    val = (e / ssum)
    ov = tl.sum(tl.where(r0 == 0, val, 0.0), 0)
    tl.store(OUT + j, ov)


@triton.jit
def _amax_softmax_dim1_fused(X, OUT, M, N,
                             BLOCK_N: tl.constexpr):
    # Reference (dim==1):
    #   amax = amax(x, dim=1, keepdim=True)   # shape ( J, 1): amax[i] = max_j x[i, j]
    #   out  = softmax(amax, dim=1)           # softmax over the size-1 dim1 of (M, 1)
    i = tl.program_id(0)
    n_i = tl.arange(0, BLOCK_N)
    ncol = n_i < N
    xrow = tl.load(X + i * N + n_i, mask=ncol, other=float('-inf'))
    amax_i = tl.max(xrow, 0)              # scalar: max over reduction dim1
    r0 = tl.arange(0, 1)
    kept = tl.full((1,), amax_i, dtype=X.dtype.element_ty)
    smax = tl.max(kept, 0)
    e = tl.exp(kept - smax)
    ssum = tl.sum(e, 0)
    val = (e / ssum)
    ov = tl.sum(tl.where(r0 == 0, val, 0.0), 0)
    tl.store(OUT + i, ov)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        M, N = x.shape
        dev = x.device
        if dim == 0:
            out = torch.empty((1, N), device=dev, dtype=x.dtype)
            _amax_softmax_dim0_fused[(N,)](x, out, M, N, BLOCK_M=triton.next_power_of_2(M))
            return out
        else:
            out = torch.empty((M, 1), device=dev, dtype=x.dtype)
            _amax_softmax_dim1_fused[(M,)](x, out, M, N, BLOCK_N=triton.next_power_of_2(N))
            return out
