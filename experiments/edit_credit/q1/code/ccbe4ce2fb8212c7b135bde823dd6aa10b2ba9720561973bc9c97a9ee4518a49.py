import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # Load transposed so the reduction axis (rows) is the last (contiguous) axis.
    # tile[n, m] = x[m, n]
    x = tl.load(X + offs_m[None, :] * N + offs_n[:, None],
                mask=mask_m[None, :] & mask_n[:, None], other=0.0)

    # Inclusive cumsum along rows (last axis)
    cs = tl.cumsum(x, axis=1)

    # Sort ascending along rows (last axis)
    s = tl.sort(cs)

    # Store with a transposed pointer layout so data s[n, m] lands at out[m, n].
    ptr = OUT + offs_m[None, :] * N + offs_n[:, None]
    tl.store(tl.trans(ptr), s, mask=mask_m[None, :] & mask_n[:, None])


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
