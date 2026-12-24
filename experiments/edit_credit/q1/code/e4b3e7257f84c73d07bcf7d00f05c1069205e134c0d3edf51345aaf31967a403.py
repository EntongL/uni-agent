import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N, nprog: tl.constexpr, BLOCK: tl.constexpr):
    # Sanctioned idiom: fixed grid of 256 programs looping tiles via
    # tl.num_programs(0). Each program owns exactly one row r; the masked
    # upper-triangular output positions within a row are scattered using an
    # analytic exclusive prefix (row base + intra-row exclusive cumsum).
    offs = tl.arange(0, BLOCK)
    j = offs

    for it in range(tl.program_id(0), nprog, tl.num_programs(0)):
        r = it
        if r >= M:
            break

        # Exclusive prefix over previous rows r' in [0, r):
        #   sum_{r'=0}^{r-1} (N - r') = r*N - r*(r-1)//2.
        base = r * N - (r * (r - 1)) // 2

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

        # Fixed grid of 256 programs looping tiles via tl.num_programs(0).
        # nprog = M when M <= 256 (each program owns one row), else 256.
        # Total program count stays far below the 65535 coreDim limit.
        nprog = min(256, M)
        if out_total > 0:
            _triu_masked_select_kernel[(nprog,)](x, out, M, N, nprog=nprog, BLOCK=BLOCK)

        return out
