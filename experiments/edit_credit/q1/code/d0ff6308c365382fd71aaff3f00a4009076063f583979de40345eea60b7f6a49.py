import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, R, C, N, P,
                               ROW_TILE: tl.constexpr, ROW_TILE_PAD: tl.constexpr):
    # Upper-triangular masked select over the leading two dims; N = max(R, C).
    # x_flat(r,c) = r*C + c.  Row r owns global flat offsets k in [S_r, S_r+n_r) with
    # S_r = T(b)+T(r), n_r = r+1, and element (r, c) sits at k = S_r + (c - (N-1-r)).
    # Every 2-D operand below is materialized to the full (P,P) grid first (NPU broadcast
    # only works between full-shape tensors, not 1-dim expansion), then a masked load picks
    # the unique owning row per k.  No masked reductions are used.
    b = tl.program_id(0) * ROW_TILE_PAD
    rt = tl.arange(0, ROW_TILE_PAD)[:, None]            # row index, shape (P,1)
    kk = tl.arange(0, ROW_TILE_PAD)[None, :]            # local slot, shape (1,P)

    r2 = tl.arange(0, ROW_TILE_PAD)[:, None]            # (P,1)
    c2 = tl.arange(0, ROW_TILE_PAD)[None, :]            # (1,P)
    rfull = r2 + c2                                     # (P,P) broadcast
    cfull = r2 * 0 + c2                                 # (P,P) broadcast

    rr = b + r2                                         # (P,1) global row
    row_valid = rr < R                                  # (P,1)
    n_r = tl.where(row_valid, rr + 1, 0)                # (P,1) masked count in row r
    col0 = N - 1 - rr                                   # (P,1) first col of row r
    S_r = ((b * (N + 1)) // 2) + (rr * rr) // 2         # (P,1) first global flat offset of row r
    x0 = rr * C + col0                                  # (P,1) x_flat(r, col0)

    k = b + c2                                          # (1,P) global flat offset
    total = (N * (N + 1)) // 2
    valid = k < total                                   # (1,P)

    # 2-D predicates; each expanded to full (P,P) before combining.
    inrow = k >= S_r                                    # (P,P)
    below = k < (S_r + n_r)                             # (P,P)
    m = valid & inrow & below                           # (P,P): k owned by row r (unique)

    cval = k - S_r                                      # (P,P) candidate col for (r,k)
    xoff = x0 + cval * (C + 1)                          # (P,P) x_flat(r, cval)
    vals = tl.load(x_ptr + xoff, mask=m, other=0.0)     # (P,P)
    acc = tl.sum(vals, 0)                               # (P,)
    tl.store(out_ptr + k, acc, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R, C = x.shape
        N = max(R, C)
        total = N * (N + 1) // 2
        if total == 0:
            return x.new_empty((0,))
        out = torch.empty((total,), dtype=x.dtype, device=x.device)

        ROW_TILE = 64
        ROW_TILE_PAD = triton.next_power_of_2(ROW_TILE)
        P = ROW_TILE_PAD
        n_tiles = (N + ROW_TILE - 1) // ROW_TILE
        _triu_masked_select_kernel[(n_tiles,)](x, out, R, C, N, P,
                                               ROW_TILE=ROW_TILE, ROW_TILE_PAD=ROW_TILE_PAD)
        return out
