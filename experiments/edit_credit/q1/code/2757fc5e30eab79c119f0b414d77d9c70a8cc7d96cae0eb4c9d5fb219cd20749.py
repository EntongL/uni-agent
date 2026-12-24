import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Sum-reduction kernels for the reference op:
#     x = torch.sum(x, dim=self.dim)
#     x = torch.clone(x)
# torch.sum keeps the reduced axis in its original *slot*, so the result layout
# is not a canonical permute:
#     sum dim 0 of (M,N) -> (N,)      (contiguous, strides (1,))
#     sum dim 1 of (M,N) -> (M,)      (strided, strides (N,))
# For the last (contiguous) axis a single vectorized sum is used; otherwise a
# strided multi-row loop sums the non-contiguous axis.  Every scalar offset is
# materialized with tl.full(...,1) so each pointer expression is an explicit
# vector (required by the NPU Triton compiler).
# ---------------------------------------------------------------------------


@triton.jit
def _reduce_sum_lastdim(x_ptr, out_ptr,
                        R, S,
                        BLOCK_SIZE: tl.constexpr):
    r = tl.full(1, tl.program_id(0), tl.int32)          # fixed row prefix
    offs_s = tl.arange(0, BLOCK_SIZE)
    base = r * S
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, S, BLOCK_SIZE):
        col = i + offs_s
        msk = col < S
        acc += tl.load(x_ptr + base + col, mask=msk, other=0.0).to(tl.float32)
    tl.store(out_ptr + r, tl.sum(acc).to(out_ptr.dtype.element_ty))


@triton.jit
def _reduce_sum_dim0(x_ptr, out_ptr,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    n = tl.full(1, tl.program_id(0), tl.int32)          # fixed col
    offs_m = tl.arange(0, BLOCK_SIZE)
    base = n
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, M, BLOCK_SIZE):
        row = i + offs_m
        msk = row < M
        acc += tl.load(x_ptr + row * N + base, mask=msk, other=0.0).to(tl.float32)
    tl.store(out_ptr + n, tl.sum(acc).to(out_ptr.dtype.element_ty))


@triton.jit
def _reduce_sum_dim1(x_ptr, out_ptr,
                     M, N,
                     BLOCK_SIZE: tl.constexpr):
    m = tl.full(1, tl.program_id(0), tl.int32)          # fixed row
    offs_n = tl.arange(0, BLOCK_SIZE)
    base = m * N
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(0, N, BLOCK_SIZE):
        col = i + offs_n
        msk = col < N
        acc += tl.load(x_ptr + base + col, mask=msk, other=0.0).to(tl.float32)
    tl.store(out_ptr + m, tl.sum(acc).to(out_ptr.dtype.element_ty))


# Elementwise copy -> implements the trailing torch.clone(x): the returned
# buffer is produced by a real tl.store, not just the reduce output buffer.
@triton.jit
def _copy_vec(src_ptr, dst_ptr, n_elem, BLOCK_SIZE: tl.constexpr):
    base = tl.full(1, tl.program_id(0) * BLOCK_SIZE, tl.int32)
    offs = base + tl.arange(0, BLOCK_SIZE)
    msk = offs < n_elem
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=msk), mask=msk)


def _next_pow2(n):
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
        S = _next_pow2(x.shape[d])
        B = min(S, 256)

        if d == ndim - 1:
            R = 1
            for k in range(ndim - 1):
                R *= x.shape[k]
            out = torch.empty((R,), dtype=x.dtype, device=dev)
            _reduce_sum_lastdim[(R,)](x, out, R, x.shape[d], BLOCK_SIZE=B)
        elif d == 0:
            M, N = x.shape[0], x.shape[1]
            out = torch.empty((N,), dtype=x.dtype, device=dev)
            _reduce_sum_dim0[(N,)](x, out, M, N, BLOCK_SIZE=B)
        else:
            M, N = x.shape[0], x.shape[1]
            out = torch.empty((M,), dtype=x.dtype, device=dev)
            _reduce_sum_dim1[(M,)](x, out, M, N, BLOCK_SIZE=B)

        clone = torch.empty_like(out)
        n_elem = out.numel()
        CB = 256
        _copy_vec[(triton.cdiv(n_elem, CB),)](out, clone, n_elem, BLOCK_SIZE=CB)
        return clone


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
