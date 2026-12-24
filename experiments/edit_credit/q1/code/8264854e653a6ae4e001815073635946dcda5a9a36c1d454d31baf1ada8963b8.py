import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # x shape: (B, N, M)
    # result: torch.any(torch.erf(x), dim=1) -> shape (B, M)
    # erf(x) == 0 iff x == 0, so any(erf(x) != 0, dim=1) == any(x != 0, dim=1)
    b = tl.program_id(0)
    m_start = tl.program_id(1) * BLOCK_M

    cols = m_start + tl.arange(0, BLOCK_M)
    result = tl.zeros((BLOCK_M,), dtype=tl.int32)

    for n_start in range(0, N, BLOCK_N):
        rows = n_start + tl.arange(0, BLOCK_N)
        tile = tl.load(x_ptr + (b * N + rows)[:, None] * M + cols[None, :],
                       mask=(rows < N)[:, None] & (cols < M)[None, :],
                       other=0.0)
        nonzero = tl.abs(tile) > 0.0
        col_any = tl.max(tl.where(nonzero, 1, 0), axis=0)
        result = result | col_any

    tl.store(out_ptr + b * M + cols, result, mask=cols < M)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        B, N, M = shape[0], shape[1], shape[2]
        out = torch.empty((B, M), dtype=torch.bool, device=x.device)

        BLOCK_N = 32
        BLOCK_M = 64

        grid = (B, (M + BLOCK_M - 1) // BLOCK_M)
        _erf_any_kernel[grid](x, out, N, M, BLOCK_N=BLOCK_N, BLOCK_M=BLOCK_M)

        return out
