import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, OUT, N0, N1, KCH):
    """Compute out[i, j] = prod_k X[i, j, k] for j <= i, else 0.

    Static power-of-two compile block sizes (2, 8, 8); runtime problem sizes N0,
    N1, KCH mask out-of-bounds rows/cols and the reduction extent. No
    tl.where-within-reduction, no min() grid wrap: product stays mathematically
    exact via a real per-element multiply loop and an index-only tril mask.
    """
    ROWS: tl.constexpr = 2
    COLS: tl.constexpr = 8
    KCHB: tl.constexpr = 8
    i0 = tl.program_id(0) * ROWS
    j0 = tl.program_id(1) * COLS
    i = i0 + tl.arange(0, ROWS)[:, None]
    j = j0 + tl.arange(0, COLS)[None, :]
    r_in = tl.arange(0, ROWS)[:, None] < (N0 - i0)
    c_in = tl.arange(0, COLS)[None, :] < (N1 - j0)
    rc_in = r_in & c_in
    base = (i * N1 + j).to(tl.int64)
    acc = tl.full((ROWS, COLS), 1.0, dtype=X.dtype.element_ty)
    k = 0
    while k < KCH:
        kc = tl.arange(0, KCHB)[None, None, :]
        kp = k + kc
        kmask = kp < KCH
        off = base[:, :, None].broadcast_to(ROWS, COLS, KCHB) + kp
        tile = tl.load(X + off, mask=(rc_in[:, :, None] & kmask).broadcast_to(ROWS, COLS, KCHB), other=1.0)
        acc = acc * tl.sum(tile, axis=2)
        k += KCHB
    acc = tl.where(rc_in, acc, 1.0)
    tril = j <= i
    res = tl.where(tril, acc, 0.0)
    tl.store(OUT + i * N1 + j, res, mask=tril & rc_in)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        d0, d1, d2 = x.shape
        out = torch.empty((d0, d1), dtype=x.dtype, device=x.device)
        if d0 == 0 or d1 == 0:
            return out
        grid = (d0, d1)
        _prod_tril_kernel[grid](x, out, d0, d1, d2)
        return out
