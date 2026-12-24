import torch
import triton
import triton.language as tl


@triton.jit
def _masked_select_triu_kernel(
    X,
    OUT,
    R,
    C,
    N,
    TWO_C,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    offs = tl.where(mask, offs, 0)

    # Upper-triangular masked_select. Row i (0..R-1, R <= C) holds the
    # upper-triangular entries (i, j) with j >= i and contributes (C - i)
    # values. Row i starts at flat index f(i) = (i*(2*C - i - 1))//2 =
    # (2*C*i - i*i - i)//2 and f(R) = N, so f is strictly increasing. Element
    # (i, j) sits at flat f(i) + (j - i). For flat index k in [0, N-1] the row
    # is i = max{r : f(r) <= k}; j = k - f(i) >= i.
    #
    # We evaluate g(r) = 2*C*r - r*r - r = 2*f(r) exactly as int32. It is even
    # (odd term i*i+i cancels), and 2*C*r = TWO_C*r stays even (TWO_C is even,
    # r*i*i+r is even), so the even-division identity (a-b)//2 == (a//2)-(b//2)
    # makes f(r) == (TWO_C*r)//2 - (r*r + r)//2 exactly -- no odd/2 rounding.
    # Binary search over the invariant f(lo) <= k < f(hi), lo in [0,R-1],
    # hi in [1,R]; hi=R uses the scalar N (f(R)=N), hi< R uses vector g.
    lo = tl.zeros_like(offs, tl.int32)
    hi = tl.full(offs.shape, R, tl.int32)
    for _ in range(8):
        mid = (lo + hi) // 2
        gmid = TWO_C * mid - mid * mid - mid
        fmid = (TWO_C * mid) // 2 - (mid * mid + mid) // 2
        feasible = (fmid <= offs) & (mid < hi)
        lo = tl.where(feasible, mid, lo)
        hi = tl.where(feasible, hi, mid)

    i = lo
    fi = (TWO_C * i) // 2 - (i * i + i) // 2
    j = offs - fi

    xval = tl.load(X + i * C + j, mask=mask)
    tl.store(OUT + offs, xval, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        # Row i (0..R-1) contributes (C - i) elements when R <= C.
        # N = R*C - R*(R-1)//2 (== sum_{i=0}^{R-1} (C - i)).
        N = R * C - R * (R - 1) // 2
        out = torch.empty(N, dtype=x.dtype, device=x.device)
        if N <= 0:
            return out
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _masked_select_triu_kernel[grid](x, out, R, C, N, 2 * C, BLOCK_SIZE=BLOCK_SIZE)
        return out
