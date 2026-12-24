import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr):
    # x is (N, M). Compute cumsum along dim 0, then sort along dim 0.
    # Load the whole column block: N rows, M cols.
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M)
    mask_n = offs_n < N
    x = tl.load(x_ptr + offs_n[:, None] * M + offs_m[None, :],
                mask=mask_n[:, None], other=0.0)
    # cumsum along dim 0 (rows)
    c = tl.cumsum(x, axis=0)
    # sort along dim 0 (rows): ascending
    s = tl.sort(c, axis=0)
    tl.store(out_ptr + offs_n[:, None] * M + offs_m[None, :], s,
             mask=mask_n[:, None])


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, M = x.shape
        out = torch.empty_like(x)
        BLOCK_N = triton.next_power_of_2(N)
        _cumsum_sort_kernel[(1,)](x, out, N, M, BLOCK_N=BLOCK_N)
        return out
