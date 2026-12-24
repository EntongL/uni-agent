import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N, nprog, BLOCK: tl.constexpr):
    # Fixed grid of nprog programs (dim0) x ceil(M/nprog) tiles (dim1).
    # Each program owns exactly one row r; no cross-program prefix needed.
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    r = pid0 + pid1 * nprog
    if r >= M:
        return

    # Count of masked positions in row r: j in [0, N) with j >= r -> N - r.
    # (unused, kept for clarity)
    # Count of masked positions in row r: N - r.
    # Exclusive prefix over previous rows r' in [0, r):
    #   sum_{r'=0}^{r-1} (N - r') = r*N - r*(r-1)//2.
    base = r * N - (r * (r - 1)) // 2

    offs = tl.arange(0, BLOCK)
    j = offs
    keep = j >= r
    x = tl.load(X + r * N + j, mask=keep, other=0.0)

    # Intra-row exclusive prefix count among kept positions j' in [0, j):
    #   count = j + 1 - r when j >= r, else 0.
    intra = tl.where(keep, j + 1 - r, 0)
    excl = tl.cumsum(intra, 0) - intra  # exclusive cumsum

    pos = base + excl
    tl.store(OUT + pos, x, mask=keep)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        if x.dim() != 2:
            raise ValueError("expected a 2-D tensor")
        M, N = x.shape
        out_total = (M * (2 * N - M + 1)) // 2
        out = torch.empty(out_total, dtype=x.dtype, device=x.device)

        # In-row vector width: power of 2 >= N, capped by Triton max block.
        BLOCK = min(triton.next_power_of_2(max(1, N)), 65536)

        # Grid: (nprog, tiles) with nprog * tiles == M, nprog <= 256, and
        # total program count well below the 65535 coreDim limit.
        import math
        nprog = min(256, M)
        while nprog > 1 and nprog * math.ceil(M / nprog) > 65535:
            nprog = nprog // 2
        nprog = min(nprog, M)
        tiles = math.ceil(M / nprog)
        if out_total > 0:
            _triu_masked_select_kernel[(nprog, tiles)](x, out, M, N, nprog, BLOCK=BLOCK)

        return out
