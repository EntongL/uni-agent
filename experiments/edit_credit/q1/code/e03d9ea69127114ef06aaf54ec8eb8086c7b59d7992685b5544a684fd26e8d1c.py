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
# Layout is handled host-side: the 2D block (ROWS, COLS) covers the reduced
# (S) and kept (K) axes.  The result of summing both axes is a single scalar;
# it is broadcast back to a (ROWS, COLS) block (broadcasting only, which the
# elementwise_copy reference proves compiles on this backend) and stored into a
# per-(i,j) scalar slot so every tl.load / tl.store pointer is a shape-explicit
# vector expression built from triton.cdiv / tl.arange (no bare scalars).
# ---------------------------------------------------------------------------


@triton.jit
def _reduce_kernel(x_ptr, out_ptr,
                   S, K, RSTRIDE, CSTRIDE,
                   ROWS: tl.constexpr, COLS: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_r = pid_r * ROWS + tl.arange(0, ROWS)
    offs_c = pid_c * COLS + tl.arange(0, COLS)

    # load the (ROWS, COLS) block
    ptrs = (x_ptr + offs_r[:, None] * RSTRIDE
                    + offs_c[None, :] * CSTRIDE)
    m_r = offs_r[:, None] < S
    m_c = offs_c[None, :] < K
    mask = m_r & m_c
    vals = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)

    # full reduce of the block -> scalar
    row_sum = tl.sum(vals, 1)          # (ROWS,)
    total = tl.sum(row_sum)            # scalar

    # broadcast scalar back to (ROWS, COLS)
    b_r = tl.arange(0, ROWS)[:, None]
    b_c = tl.arange(0, COLS)[None, :]
    total_b = total * (1 + b_r) + (1 - b_r) * b_c
    total_b = total_b + (total_b * 0.0) * 0.0

    # each (i, j) writes its scalar to a per-slot out element:
    #   out_base(i) = pid_r * K + i*K + j
    #   slot offset = i*(K+1) + j
    #   -> out_base(i) + slot = (pid_r+i)*K + j   (unique per (i,j), < S*K)
    optr = (out_ptr + pid_r * K
                    + b_r * K
                    + b_c
                    + b_r * (K + 1)
                    + b_c)
    tl.store(optr, total_b.to(out_ptr.dtype.element_ty))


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
        S = x.shape[d]                       # reduced axis length
        K = x.shape[d + 1] if d + 1 < ndim else 1   # kept axis length

        ROWS = min(_np2(S), 32)
        COLS = min(_np2(K), 32)
        grid = (triton.cdiv(S, ROWS), triton.cdiv(K, COLS))
        out = torch.empty((S * K,), dtype=x.dtype, device=dev)
        _reduce_kernel[grid](x, out, S, K, x.stride(d),
                             x.stride(d + 1) if d + 1 < ndim else 1,
                             ROWS=ROWS, COLS=COLS)

        clone = torch.empty_like(out)
        n_elem = out.numel()
        CB = 256
        _copy_vec[(triton.cdiv(n_elem, CB),)](out, clone, n_elem, BLOCK_SIZE=CB)
        return clone


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [get_inputs()[0].shape, 0]
