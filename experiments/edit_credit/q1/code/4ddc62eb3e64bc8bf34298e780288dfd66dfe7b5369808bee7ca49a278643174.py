import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(x_ptr, out_ptr, N, M: tl.constexpr, BLOCK_N: tl.constexpr):
    # x is (N, M). Compute cumsum along dim 0, then sort along dim 0.
    # Load transposed so the N (sort) dimension is the last axis.
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, M)
    mask_n = offs_n < N
    # shape (M, BLOCK_N): rows = M columns, cols = N rows of x
    xt = tl.load(x_ptr + offs_n[None, :] * M + offs_m[:, None],
                 mask=mask_n[None, :], other=0.0)
    # cumsum along the N axis (last axis)
    c = tl.cumsum(xt, axis=1)
    # sort along the N axis (last axis): ascending
    s = tl.sort(c)
    tl.store(out_ptr + offs_n[None, :] * M + offs_m[:, None], s,
             mask=mask_n[None, :])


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
