import torch
import triton
import triton.language as tl


@triton.jit
def _xor_partner(x, B: tl.constexpr, m: tl.constexpr):
    """Return y with y[i] = x[i ^ (1<<m)] for a register vector of size B (pow2)."""
    j = 1 << m
    C = j
    A = B // (2 * j)
    t = x.reshape(A, 2, C)
    u = tl.permute(t, (0, 2, 1))
    lo, hi = tl.split(u)
    w = tl.join(hi, lo)
    v = tl.permute(w, (0, 2, 1))
    return v.reshape(B)


@triton.jit
def _sort_rows_inreg_kernel(X_ptr, M, B: tl.constexpr):
    row_id = tl.program_id(0)
    offs = tl.arange(0, B)
    base = X_ptr + row_id * B
    x = tl.load(base + offs)

    m = 0
    while (1 << (m + 1)) <= B:
        k = 1 << (m + 1)
        j = 1 << m
        partner = _xor_partner(x, B, m)
        xv = x
        xj = partner
        a_part = offs // k
        asc = (a_part % 2) == 0
        offs_low = (offs & j) == 0
        mn = tl.minimum(xv, xj)
        mx = tl.maximum(xv, xj)
        val = tl.where(asc, tl.where(offs_low, mn, mx),
                       tl.where(offs_low, mx, mn))
        x = val
        m = m + 1

    tl.store(base + offs, x)


def _is_pow2(n):
    return n > 0 and (n & (n - 1)) == 0


def _next_pow2(n):
    p = 1
    while p < n:
        p = p * 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, dim, weight_shape):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(*weight_shape))
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        dim = self.dim
        ndim = x.dim()
        moved = (dim != ndim - 1)
        if moved:
            x = x.movedim(dim, ndim - 1)
        shape = x.shape
        N = shape[-1]
        M = x.numel() // N
        x2 = x.reshape(M, N)

        if _is_pow2(N):
            out = x2.contiguous()
            B = N
            grid = (M,)
            _sort_rows_inreg_kernel[grid](out, M, B=B)
        else:
            Np = _next_pow2(N)
            pad = torch.full((M, Np), float("-inf"), dtype=x.dtype, device=x.device)
            cols = tl  # noqa
            padded = pad
            idx_n = torch.arange(N, device=x.device)
            padded[:, idx_n] = x2
            B = Np
            grid = (M,)
            _sort_rows_inreg_kernel[grid](padded, M, B=B)
            out = padded[:, :N].contiguous()

        res = out.reshape(shape)
        if moved:
            res = res.movedim(ndim - 1, dim)
        return res
