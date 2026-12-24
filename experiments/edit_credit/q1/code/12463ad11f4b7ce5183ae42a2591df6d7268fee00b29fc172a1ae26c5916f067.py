import torch
import triton
import triton.language as tl


@triton.jit
def _count_kernel(R, C, out_ptr, BLOCK: tl.constexpr):
    # N = # {(r,c): 0<=r<R, 0<=c<C, c>=r} in row-major order.
    # Row r contributes (r+1) elements (R<=C).  N = R*(R+1)//2.
    offs = tl.arange(0, BLOCK)
    r = tl.program_id(0) * BLOCK + offs
    m = r < R
    vals = (r + 1).to(tl.int64)
    vals = tl.where(m, vals, 0)
    tl.store(out_ptr, tl.sum(vals, axis=0))


@triton.jit
def _gather_kernel(X, OUT, R, C, N, BLOCK: tl.constexpr):
    # Upper-triangular (c >= r) masked_select of X (R x C), row-major flatten.
    # Row r holds columns [C-1-r, C-1] -> (r+1) elems; row_start(r)=r*(r+1)//2.
    # For each flattened output index n, recover (r, c) and write X[r, c] -> OUT[n].
    offs = tl.arange(0, BLOCK)
    n = tl.program_id(0) * BLOCK + offs
    mask = n < N

    # find r = max r in [0,R) with row_start(r) = r*(r+1)//2 <= n.
    lo = tl.zeros((BLOCK,), dtype=tl.int32)
    hi = tl.full((BLOCK,), R, dtype=tl.int32)
    for _ in range(0, 32):
        mid = (lo + hi) // 2
        smid = (mid * (mid + 1)) // 2
        cond = smid <= n
        lo = tl.where(cond, mid, lo)
        hi = tl.where(cond, hi, mid)
    r = tl.minimum(lo, R - 1)
    r64 = r.to(tl.int64)
    row_start = (r64 * (r64 + 1)) // 2
    k = n.to(tl.int64) - row_start
    c = (C - 1 - r) + k.to(tl.int32)
    c = tl.maximum(c, 0)
    c = tl.minimum(c, C - 1)
    idx = r64 * C + c.to(tl.int64)
    xval = tl.load(X + idx, mask=mask, other=0)
    tl.store(OUT + n, xval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        buf = torch.empty(1, dtype=torch.int64, device=x.device)
        if R <= 0:
            buf.fill_(0)
        else:
            B = max(16, triton.next_power_of_2(R))
            _count_kernel[(triton.cdiv(R, B),)](R, C, buf, BLOCK=B)
        N = int(buf.item())
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        if N == 0:
            return out
        BLOCK = 128
        _gather_kernel[(triton.cdiv(N, BLOCK),)](x, out, R, C, N, BLOCK=BLOCK)
        return out
