import torch
import triton
import triton.language as tl


@triton.jit
def _triu_masked_select_kernel(X, OUT, M, N, BLOCK: tl.constexpr):
    # Each program handles one row r.
    r = tl.program_id(0)

    # Count of masked positions in row r: j in [0, N) with j >= r  ->  N - r.
    cnt = N - r

    # Exclusive prefix over previous rows r' in [0, r):
    # sum_{r'=0}^{r-1} (N - r') = r*N - r*(r-1)//2.
    base = r * N - (r * (r - 1)) // 2

    offs = tl.arange(0, BLOCK)
    j = offs
    keep = j >= r
    x = tl.load(X + r * N + j, mask=keep, other=0.0)

    # Intra-row exclusive prefix count among kept positions j' in [0, j):
    #   j' >= r  <=>  r' <= j'  where r' = max(0, r).
    # count(r, j) = max(0, j + 1 - r) - max(0, r)
    #            = j + 1 - r   when j >= r, else 0.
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

        BLOCK = triton.next_power_of_2(max(1, N))
        if out_total > 0:
            _triu_masked_select_kernel[(M,)](x, out, M, N, BLOCK=BLOCK)

        return out
