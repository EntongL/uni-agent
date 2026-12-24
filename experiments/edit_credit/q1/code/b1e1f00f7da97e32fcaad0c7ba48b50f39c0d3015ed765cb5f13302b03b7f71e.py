import torch
import triton
import triton.language as tl


@triton.jit
def _stage(x, offs, m: tl.constexpr, B: tl.constexpr):
    j = 1 << m
    k = 1 << (m + 1)
    C = j
    A = B // (2 * j)
    t = x.reshape(A, 2, C)
    u = tl.permute(t, (0, 2, 1))
    lo, hi = tl.split(u)
    w = tl.join(hi, lo)
    v = tl.permute(w, (0, 2, 1))
    partner = v.reshape(B)
    a_part = offs // k
    asc = (a_part % 2) == 0
    offs_low = (offs & j) == 0
    mn = tl.minimum(x, partner)
    mx = tl.maximum(x, partner)
    return tl.where(asc, tl.where(offs_low, mn, mx),
                    tl.where(offs_low, mx, mn))


@triton.jit
def _sort_recur(x, offs, m: tl.constexpr, B: tl.constexpr):
    if (1 << (m + 1)) <= B:
        x = _stage(x, offs, m, B)
        x = _sort_recur(x, offs, m + 1, B)
    return x


@triton.jit
def _sort_rows_kernel(X_ptr, M, B: tl.constexpr):
    row_id = tl.program_id(0)
    offs = tl.arange(0, B)
    base = X_ptr + row_id * B
    x = tl.load(base + offs)
    x = _sort_recur(x, offs, 0, B)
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

        pow2 = _is_pow2(N)
        if pow2:
            out = x2.contiguous()
            B = N
        else:
            B = _next_pow2(N)
            padded = torch.full((M, B), float("-inf"), dtype=x.dtype, device=x.device)
            idx_n = torch.arange(N, device=x.device)
            padded[:, idx_n] = x2
            out = padded
        grid = (M,)
        _sort_rows_kernel[grid](out, M, B=B)
        if not pow2:
            out = out[:, :N].contiguous()

        res = out.reshape(shape)
        if moved:
            res = res.movedim(ndim - 1, dim)
        return res
