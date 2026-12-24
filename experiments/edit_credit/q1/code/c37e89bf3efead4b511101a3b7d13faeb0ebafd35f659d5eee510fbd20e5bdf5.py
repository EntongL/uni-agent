import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_sort_kernel(X, OUT, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    mask_m = offs_m < M

    # Load the full M x N tile (row-major: stride N along m, stride 1 along n)
    x = tl.load(X + offs_m[:, None] * N + offs_n[None, :],
                mask=mask_m[:, None] & mask_n[None, :], other=0.0)

    # Inclusive cumsum along dim 0 (rows)
    cs = tl.cumsum(x, axis=0)

    # Sort ascending along dim 0 (rows)
    s = tl.sort(cs, axis=0)

    tl.store(OUT + offs_m[:, None] * N + offs_n[None, :], s,
             mask=mask_m[:, None] & mask_n[None, :])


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
