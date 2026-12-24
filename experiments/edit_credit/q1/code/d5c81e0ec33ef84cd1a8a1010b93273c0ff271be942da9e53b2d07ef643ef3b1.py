import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference op:
#     x = torch.sum(x, dim=self.dim)
#     x = torch.clone(x)
# torch.sum keeps the reduced axis in its original *slot*, so the result layout
# is NOT a canonical permute:
#     sum dim 0 of (M,N) -> (N,)     (contiguous, strides (1,))
#     sum dim 1 of (M,N) -> (M,)     (strided,     strides (N,))
#
# Each program reduces one output element: a masked vector tl.load along the
# reduced axis, tl.sum over the vector, then one scalar tl.store whose pointer
# is `out_ptr + tl.arange(0,1) + <element index>` (the same pointer form the
# proven elementwise_copy kernel uses).  Only tl.load / tl.sum / tl.store /
# tl.arange / tl.program_id are used (no tl.full, no broadcasting).  A separate
# elementwise copy kernel performs the trailing torch.clone(x).
# ---------------------------------------------------------------------------


@triton.jit
def _reduce_dim1(x_ptr, out_ptr,
                 M, N,
                 BLOCK_SIZE: tl.constexpr):
    # m = fixed row (output element).  Sum cols n in [0, N).
    m = tl.program_id(0)
    base = m * N
    offs = tl.arange(0, BLOCK_SIZE)
    msk = offs < N
    vals = tl.load(x_ptr + base + offs, mask=msk, other=0.0).to(tl.float32)
    total = tl.sum(vals)
    tl.store(out_ptr + tl.arange(0, 1) + m, total.to(out_ptr.dtype.element_ty))


@triton.jit
def _reduce_dim0(x_ptr, out_ptr,
                 M, N,
                 BLOCK_SIZE: tl.constexpr):
    # n = fixed column (output element).  Sum rows m in [0, M) (strided load).
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    msk = offs < M
    vals = tl.load(x_ptr + offs * N + n, mask=msk, other=0.0).to(tl.float32)
    total = tl.sum(vals)
    tl.store(out_ptr + tl.arange(0, 1) + n, total.to(out_ptr.dtype.element_ty))


@triton.jit
def _copy_vec(src_ptr, dst_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask), mask=mask)


def _np2(n):
    p = 1
    while p < n:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        dev = x.device
        ndim = x.dim()
        d = int(self.dim) % ndim
        M, N = x.shape[0], x.shape[1]

        if d == 0:
            out = torch.empty((N,), dtype=x.dtype, device=dev)
            _reduce_dim0[(N,)](x, out, M, N, BLOCK_SIZE=min(_np2(M), 256))
        else:
            out = torch.empty((M,), dtype=x.dtype, device=dev)
            _reduce_dim1[(M,)](x, out, M, N, BLOCK_SIZE=min(_np2(N), 256))

        clone = torch.empty_like(out)
        n_elem = out.numel()
        CB = 256
        _copy_vec[(triton.cdiv(n_elem, CB),)](out, clone, n_elem, BLOCK_SIZE=CB)
        return clone


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
