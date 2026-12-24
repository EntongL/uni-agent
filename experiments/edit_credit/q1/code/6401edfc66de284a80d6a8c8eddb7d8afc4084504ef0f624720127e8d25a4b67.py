import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(x_ptr, out_ptr, R, C, N, P,
                               ROW_TILE: tl.constexpr, ROW_TILE_PAD: tl.constexpr):
    # Upper-triangular masked select over the leading two dims; N = max(R, C).
    # x_flat(r,c) = r*C + c.  For flat offset k (row-major select order), find the unique
    # owning row r via a masked sum over rows: element (r, c) with c = k - start[r] >= 0.
    b = tl.program_id(0) * ROW_TILE_PAD
    rt = tl.arange(0, ROW_TILE_PAD)[:, None]          # local row index, shape (P,1)
    rr = b + rt                                       # global row r
    row_valid = rr < R                                # (P,1)
    n_r = tl.where(row_valid, rr + 1, 0)              # masked count in row r (0 if invalid)
    col0 = N - 1 - rr                                 # first col of row r
    start_r = (b * (N + 1)) // 2 + (rr * rr) // 2     # first global flat offset of row r
    x0 = rr * C + col0                                # x_flat(r, col0)

    ks = tl.arange(0, ROW_TILE_PAD)[None, :]          # local slot, shape (1,P)
    k = b + ks                                        # global flat offset
    total = (N * (N + 1)) // 2
    valid = k < total                                 # (1,P)

    c = k[None, :] - start_r                          # (P,P) candidate col (masked >= 0)
    m = valid & (c >= 0) & (c < n_r)                  # (P,P): k owned by row r
    xoff = x0[:, None] + c * (C + 1)                  # (P,P) x_flat(r, c)
    vals = tl.load(x_ptr + xoff, mask=m, other=0.0)
    acc = tl.sum(vals, 0)                             # (P,)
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
