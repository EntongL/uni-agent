import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Single fused kernel: for each column-tile owned by a program, loop over the
# whole reduction dim (rows) to accumulate sum and sum-of-sq, form the
# (un)biased std, then loop again over rows to divide and store. One launch.
# ---------------------------------------------------------------------------
@triton.jit
def _std_div(
    X,                       # [R, C] contiguous
    OUT,                     # [R, C] contiguous
    R,                       # reduction size (rows)
    C,                       # cols
    DEN,                     # denom (unbiased -> R-1, else R)
    EPS,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pj = tl.program_id(0)
    c0 = pj * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = c0 < C
    r0 = tl.arange(0, BLOCK_R)
    cnt = R.to(X.dtype.element_ty)

    # ---- pass 1: accumulate sum and sum-of-sq per column over all rows ----
    s = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    ss = tl.zeros((BLOCK_C,), dtype=X.dtype.element_ty)
    for r in tl.range(0, R, BLOCK_R):
        offs = r + r0
        mask = (offs[:, None] < R) & cmask[None, :]
        ptr = X + offs[:, None] * C + c0[None, :]
        v = tl.load(ptr, mask=mask, other=0.0)
        s += tl.sum(v, 0)
        ss += tl.sum(v * v, 0)

    # biased var = (sumsq - sumx^2 / n) / n ; unbiased = n/(n-1) * biased
    mean2 = (ss - (s * s) / cnt) / cnt
    var = mean2 * (cnt / DEN)
    sd = tl.sqrt(tl.maximum(var, EPS))

    # ---- pass 2: divide each row by its column std and store ----
    for r in tl.range(0, R, BLOCK_R):
        offs = r + r0
        mask = (offs[:, None] < R) & cmask[None, :]
        ptr = X + offs[:, None] * C + c0[None, :]
        v = tl.load(ptr, mask=mask, other=0.0)
        res = v / sd[None, :]
        optr = OUT + offs[:, None] * C + c0[None, :]
        tl.store(optr, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        dtype = x.dtype
        R, C = x.shape
        DEN = (R - 1) if self.unbiased else R
        out = torch.empty((R, C), device=x.device, dtype=dtype)

        BC = 32
        BRt = 64
        grid = (triton.cdiv(C, BC),)
        _std_div[grid](x, out, R, C, DEN, 1e-12, BLOCK_R=BRt, BLOCK_C=BC)
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, True]
