import torch
import triton
import triton.language as tl


@triton.jit
def _triu_select_kernel(
    X_ptr, OUT_ptr,
    M, N,
    TILE: tl.constexpr,
):
    """Single program over a flat 1D row-major index space [0, M*N).

    For a global flat index g (row r = g // N, col c = g % N), the
    upper-triangular (inclusive diagonal) selection keeps element (r, c)
    iff c >= r.  Its exact row-major position in the packed output is

        out_idx = (r*N + c) - r*(r-1)//2      (valid when c >= r)

    because exactly r*(r-1)/2 kept elements precede row r.  We compute this
    with tl.where (no atomics), so every kept element lands in the same slot
    torch.masked_select uses.
    """
    base = tl.program_id(0) * TILE
    offs = base + tl.arange(0, TILE)
    total = M * N
    inb = offs < total

    r = offs // N
    c = offs % N
    keep = (c >= r) & inb

    row_off = r * N + c
    out_idx = row_off - (r * (r - 1)) // 2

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
