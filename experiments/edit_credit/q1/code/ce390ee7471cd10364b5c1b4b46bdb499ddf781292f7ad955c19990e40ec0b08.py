import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N, BLOCK: tl.constexpr):
    # One program per row r. Each program loads the full row as a masked
    # vector of width BLOCK (= next_pow2(N)) and scatters the masked
    # upper-triangular positions (j >= r) into the flattened masked_select
    # output using an analytic exclusive prefix: row base + intra-row
    # exclusive cumsum. No cross-program prefix is needed because each
    # program owns exactly one row and its output slice is analytic in r.
    r = tl.program_id(0)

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

        if out_total > 0:
            _triu_masked_select_kernel[(M,)](x, out, M, N, BLOCK=BLOCK)

        return out
