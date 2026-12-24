import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(x_ptr, out_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Load the full M x N tile (M is small, e.g. 5)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask_m = rows < M
    mask_n = cols < N
    mask = mask_m[:, None] & mask_n[None, :]
    x = tl.load(x_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0)

    # cumsum along dim 0 (rows)
    # x is [BLOCK_M, BLOCK_N]; cumsum over axis 0
    cum = tl.cumsum(x, axis=0)

    # sort along dim 0 (rows) - ascending
    # tl.sort sorts along the last axis by default; we need axis=0
    # Transpose to make the sort axis the last one
    cum_t = tl.trans(cum)  # [BLOCK_N, BLOCK_M]
    sorted_t = tl.sort(cum_t, descending=False)  # sort along last axis (axis=1 of cum_t = axis=0 of cum)
    result = tl.trans(sorted_t)  # [BLOCK_M, BLOCK_N]

    tl.store(out_ptr + rows[:, None] * N + cols[None, :], result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_sort_kernel[(1,)](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
