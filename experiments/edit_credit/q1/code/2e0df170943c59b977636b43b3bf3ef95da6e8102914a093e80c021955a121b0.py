import torch
import triton
import triton.language as tl


@triton.jit
def _triu_select_kernel(
    X_ptr, OUT_ptr,
    M, N,
    TILE: tl.constexpr,
):
    """Pack the upper triangle of a 2-D row-major tensor in one pass.

    Reference Model.forward:
        mask   = torch.triu(torch.ones_like(x)) == 1     # keep (r, c) iff c >= r
        output = torch.masked_select(x, mask)            # row-major packing

    torch.masked_select packs every kept element in row-major (r, then c)
    order.  For element (r, c) with c >= r:

      kept-before-r  = sum_{j<r} (N - j)      = r*N - r*(r-1)//2
      kept-in-row-r  = c - r                  # c=r is the r-th kept of row r
      out_idx        = kept-before-r + kept-in-row-r
                     = r*N - r*(r-1)//2 + (c - r)
                     = (r*N + c) - (r*(r+1))//2
                     = row_off - r*(r+1)//2

    where row_off = r*N + c is the flat index into x.  Every closed form below
    uses only products of two tile vectors plus //2, so there is no division by
    a tensor, no 3-D broadcast, no cross-program dependency and no atomics.
    """
    base = tl.program_id(0) * TILE
    offs = base + tl.arange(0, TILE)
    total = M * N
    inb = offs < total

    r = offs // N
    c = offs - r * N
    keep = (c >= r) & inb

    row_off = r * N + c
    # r*(r+1)//2: integer-exact because one of r, r+1 is even.
    out_idx = row_off - (r * (r + 1)) // 2

    val = tl.load(X_ptr + row_off, mask=keep, other=0.0)
    tl.store(OUT_ptr + out_idx, val, mask=keep)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        dev = x.device
        if x.dim() == 2:
            M, N = x.shape
        else:
            M, N = x.numel(), 1
            x = x.reshape(M, N)

        total_in = M * N
        # Exact upper-triangular element count (inclusive diagonal).
        total_out = M * N - M * (M - 1) // 2
        out = torch.empty(total_out, dtype=x.dtype, device=dev)

        TILE = 1024
        grid = (triton.cdiv(total_in, TILE),)
        _triu_select_kernel[grid](x, out, M, N, TILE=TILE)
        return out
