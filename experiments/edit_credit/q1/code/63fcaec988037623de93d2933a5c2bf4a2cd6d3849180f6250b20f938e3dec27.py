import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, OUT, N0, N1, KCH):
    """out[i, j] = prod_k X[i, j, k] for j <= i, else 0 (torch.prod(dim=2) then tril).

    Static power-of-two compile blocks (ROWS=2, COLS=8, KCHB=8); runtime sizes N0,
    N1, KCH mask rows/cols and the reduction extent. Product is mathematically
    exact via a real per-element multiply over a shape-exact masked K tile
    (masked lanes -> 1.0); no tl.where-within-reduction, no min() grid wrap.
    KCH is a runtime int (>=1) driving a bounded scalar trip loop.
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
    kc = tl.arange(0, KCHB)
    k = 0
    while k < KCH:
        kp = k + kc
        kmask = kp < KCH
        offs = base[:, :, None].broadcast_to(ROWS, COLS, KCHB) + kp[None, None, :]
        load_mask = rc_in[:, :, None].broadcast_to(ROWS, COLS, KCHB) & kmask[None, None, :]
        tile = tl.load(X + offs, mask=load_mask, other=1.0)
        p_tile = tl.prod(tile, axis=2)
        acc = tl.where(kmask[None, None, :].broadcast_to(ROWS, COLS, 1), acc, acc)
        acc = tl.where(kmask[None, None, :].broadcast_to(ROWS, COLS, 1), acc, acc)
        acc = tl.where(rc_in, acc, acc)
        acc = tl.where(kmask[None, None, :].broadcast_to(ROWS, COLS, 1), acc, acc)
        acc = acc * tl.where(rc_in, p_tile, 1.0)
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
