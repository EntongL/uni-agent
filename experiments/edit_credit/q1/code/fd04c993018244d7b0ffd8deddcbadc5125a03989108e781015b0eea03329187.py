import torch
import triton
import triton.language as tl


@triton.jit
def _prod_tril_kernel(X, OUT, D0, D1, D2, R, C,
                      ROWS: tl.constexpr, COLS: tl.constexpr, KCH: tl.constexpr):
    # X contiguous [D0, D1, D2]; OUT [D0, D1] contiguous row-major.
    # X addr(i,j,k) = (i*D1 + j)*D2 + k.   OUT addr(i,j) = i*D1 + j.
    # Each program owns a [ROWS, COLS] tile of the 2D (i,j) output.
    # KCH >= D2 always (D2 is tiny); the k axis is fully materialized once, no loop.
    r_off = tl.arange(0, ROWS)
    c_off = tl.arange(0, COLS)
    k_off = tl.arange(0, KCH)

    i0 = tl.program_id(0) * ROWS
    j0 = tl.program_id(1) * COLS
    i = i0 + r_off[:, None]          # [ROWS, 1]
    j = j0 + c_off[None, :]          # [1, COLS]

    r_in = r_off[:, None] < (D0 - i0)
    c_in = c_off[None, :] < (D1 - j0)
    k_in = k_off[None, None, :] < D2

    # [ROWS, COLS, KCH] -> reduce over last axis
    ptrs = X + ((i * D1 + j) * D2)[:, :, None] + k_off[None, None, :]
    tile = tl.load(ptrs, mask=r_in[:, None, None] & c_in[None, :, None] & k_in, other=1.0)
    prod = tl.sum(tile, axis=2)      # [ROWS, COLS]

    # lower-triangular on the 2D output: j_global <= i_global
    tl_mask = j <= i
    prod = tl.where(tl_mask, prod, 0.0)

    out_ptrs = OUT + (i * D1 + j)
    omask = (r_in & c_in) & tl_mask
    tl.store(out_ptrs, prod, mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        D0, D1, D2 = x.shape
        out = torch.empty((D0, D1), dtype=x.dtype, device=x.device)

        ROWS = 4
        COLS = 4
        KCH = max(1, triton.next_power_of_2(D2))
        grid = (triton.cdiv(D0, ROWS), triton.cdiv(D1, COLS))
        _prod_tril_kernel[grid](x, out, D0, D1, D2, ROWS, COLS, KCH)
        return out
