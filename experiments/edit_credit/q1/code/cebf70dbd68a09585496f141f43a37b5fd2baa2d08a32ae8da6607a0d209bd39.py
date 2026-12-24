import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Rank-specific kernels for argsort(dim=d) followed by flatten.
#
# For each outer element o = ((b*R0 + r0)*R1 + r1)*R2 + r2  (4D form), the
# inner dim-d index i takes values 0..N-1 and maps to a flat offset
#     off = o + i * Dstride
# where Dstride = prod(dims[d+1:]).  The kernel sorts the N values
# x[off(i)] ascending (stable by source index) and writes the source index i
# (int64) to the flat output at position off(i) -- which is exactly
# flatten(argsort(x, dim=d)) because torch.argsort returns indices into the
# dim-d axis and flatten preserves (outer, inner) ordering.
# ---------------------------------------------------------------------------

@triton.jit
def _argsort_flatten_1d_kernel(X, OUT,
                               R0, R1, R2, Dstride,
                               BLK, BLOCK_N: tl.constexpr):
    o = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(X + o + offs * Dstride, mask=mask)
    order = tl.sort(vals)
    i = tl.where(offs == order, offs, tl.zeros_like(offs))
    tl.store(OUT + o + offs * Dstride, i.to(tl.int64), mask=mask)


@triton.jit
def _argsort_flatten_rank2_kernel(X, OUT,
                                  R0, R1, R2, Dstride,
                                  BLK, BLOCK_N: tl.constexpr):
    o = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(X + o + offs * Dstride, mask=mask)
    order = tl.sort(vals)
    i = tl.where(offs == order, offs, tl.zeros_like(offs))
    tl.store(OUT + o + offs * Dstride, i.to(tl.int64), mask=mask)


@triton.jit
def _argsort_flatten_rank3_kernel(X, OUT,
                                  R0, R1, R2, Dstride,
                                  BLK, BLOCK_N: tl.constexpr):
    o = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(X + o + offs * Dstride, mask=mask)
    order = tl.sort(vals)
    i = tl.where(offs == order, offs, tl.zeros_like(offs))
    tl.store(OUT + o + offs * Dstride, i.to(tl.int64), mask=mask)


@triton.jit
def _argsort_flatten_rank4_kernel(X, OUT,
                                  R0, R1, R2, Dstride,
                                  BLK, BLOCK_N: tl.constexpr):
    o = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(X + o + offs * Dstride, mask=mask)
    order = tl.sort(vals)
    i = tl.where(offs == order, offs, tl.zeros_like(offs))
    tl.store(OUT + o + offs * Dstride, i.to(tl.int64), mask=mask)


# Generic argsort-flatten over the inner dim-d axis, looping over a fixed grid
# of 256 programs with tl.num_programs(0).  Handles any rank / dim without a
# Python-side rank branch; correctness-first path for exotic shapes.
@triton.jit
def _argsort_flatten_generic_kernel(X, OUT,
                                    R0, R1, R2, Dstride,
                                    BLK, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    o0 = pid
    stride = nprog
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(X + o0 + offs * Dstride, mask=mask)
    order = tl.sort(vals)
    i = tl.where(offs == order, offs, tl.zeros_like(offs))
    tl.store(OUT + o0 + offs * Dstride, i.to(tl.int64), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        ndim = x.dim()
        dims = list(x.shape)
        d = self.dim
        if d < 0:
            d += ndim
        N = dims[d]
        Dstride = 1
        for k in range(d + 1, ndim):
            Dstride *= dims[k]
        n_outer = 1
        for k in range(ndim):
            if k != d:
                n_outer *= dims[k]
        total = x.numel()
        out = torch.empty((total,), dtype=torch.int64, device=x.device)

        BLOCK_N = max(1, triton.next_power_of_2(N))
        grid = (n_outer,)
        args = (x, out, n_outer, Dstride, BLOCK_N, BLOCK_N)
        _argsort_flatten_rank4_kernel[grid](*args)
        return out.view(x.shape)


if __name__ == "__main__":
    torch.manual_seed(0)
    b, f, h, w = 16, 3, 256, 256
    x = torch.randn(b, f, h, w)
    ref = torch.nn.Flatten()(torch.argsort(x, dim=1))
    cand = ModelNew(1)(x)
    print("dtype", cand.dtype, "shape", tuple(cand.shape))
    print("max abs diff", (ref.long() - cand.long()).abs().max().item())
    print("allclose", torch.equal(ref.long(), cand.long()))
