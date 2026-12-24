import torch
import triton
import triton.language as tl


@triton.jit
def _count_upper_tri_kernel(R, C, out_ptr, BLOCK: tl.constexpr):
    # Number of (r, c) with 0<=r<R, 0<=c<C and c >= r, in row-major order.
    # Per row r (r in [0, R)): elements c in [C-1-r, C-1], count = r+1 (R <= C).
    offs = tl.arange(0, BLOCK)
    r = tl.program_id(0) * BLOCK + offs
    mask = r < R
    vals = (r + 1).to(tl.int64)
    vals = tl.where(mask, vals, 0)
    total = tl.sum(vals, axis=0)
    tl.store(out_ptr, total)


@triton.jit
def _gather_upper_tri_kernel(X, OUT, R, C, N, BLOCK: tl.constexpr):
    # For each flattened row-major output index n, recover (r, c) with c >= r and
    # write X[r, c] to OUT[n].  R <= C so the triangular region is complete:
    #   row r has (r+1) elements at columns [C-1-r, C-1].
    # row-start(r) = sum_{i<r}(i+1) = r*(r+1)/2  (strictly increasing in r).
    offs = tl.arange(0, BLOCK)
    n = tl.program_id(0) * BLOCK + offs
    mask = n < N

    # binary search: find r = max r in [0,R) with row-start(r) <= n
    lo = tl.zeros((BLOCK,), dtype=tl.int32)
    hi = tl.full((BLOCK,), R, dtype=tl.int32)
    for _ in range(0, 32):
        mid = (lo + hi) // 2
        smid = (mid * (mid + 1)) // 2
        cond = smid <= n
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid)
    r = lo
    r = tl.minimum(r, R - 1)
    r64 = r.to(tl.int64)
    row_start = (r64 * (r64 + 1)) // 2
    k = n.to(tl.int64) - row_start
    c0 = C - 1 - r
    c = c0 + k.to(tl.int32)
    c = tl.maximum(c, 0)
    c = tl.minimum(c, C - 1)
    # X is 2D contiguous (R, C); linear index = r*C + c
    idx = r64 * C + c.to(tl.int64)
    xval = tl.load(X + idx, mask=mask, other=0)
    tl.store(OUT + n, xval, mask=mask)


def _num_upper_tri(R, C, device):
    buf = torch.empty(1, dtype=torch.int64, device=device)
    if R <= 0:
        buf.fill_(0)
        return buf
    BLOCK = max(16, triton.next_power_of_2(max(1, R)))
    grid = (triton.cdiv(R, BLOCK),)
    _count_upper_tri_kernel[grid](R, C, buf, BLOCK=BLOCK)
    return buf


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        buf = _num_upper_tri(R, C, x.device)
        N = int(buf.item())
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        if N == 0:
            return out
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _gather_upper_tri_kernel[grid](x, out, R, C, N, BLOCK=BLOCK)
        return out
