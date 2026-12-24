import torch
import triton
import triton.language as tl


@triton.jit
def _count_kernel(R, C, out_ptr):
    # N = # {(r,c): 0<=r<R, 0<=c<C, c>=r} = C*C//2 + R*(C-R)//2  (R<=C).
    n = C * C // 2 + R * (C - R) // 2
    tl.store(out_ptr, n)


@triton.jit
def _gather_kernel(X, OUT, R, C, N, BLOCK: tl.constexpr):
    # Upper-triangular (c >= r) masked_select of X (R x C), row-major flatten.
    # Row r holds (r+1) elems at cols [C-1-r, C-1]; row_start(r)=r*(r+1)//2.
    # For each flattened output index n: r=(isqrt(8n+1)-1)//2 (capped at R-1),
    # c=(C-1-r)+(n-row_start(r)).
    offs = tl.arange(0, BLOCK)
    n = tl.program_id(0) * BLOCK + offs
    mask = n < N
    nn = n.to(tl.int64)

    # isqrt(8*n + 1) via integer Newton iteration (64-bit), fixed iterations.
    t = 8 * nn + 1
    y = tl.zeros((BLOCK,), dtype=tl.int64)
    for _ in range(0, 14):
        y = (y + t // (y + 1)) // 2
    r = ((y - 1) // 2).to(tl.int32)
    r = tl.maximum(r, 0)
    r = tl.minimum(r, R - 1)
    r64 = r.to(tl.int64)
    row_start = (r64 * (r64 + 1)) // 2
    k = nn - row_start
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
            _count_kernel[(1,)](R, C, buf)
        N = int(buf.item())
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        if N == 0:
            return out
        BLOCK = 128
        _gather_kernel[(triton.cdiv(N, BLOCK),)](x, out, R, C, N, BLOCK=BLOCK)
        return out
