import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_gelu_max_kernel(X, Out, C, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    # grid over M*N tiles; each program handles one (m, n) column across all C
    total_tiles = (M // BLOCK_M) * (N // BLOCK_N)
    if pid >= total_tiles:
        return
    tiles_per_row = N // BLOCK_N
    m_tile = pid // tiles_per_row
    n_tile = pid % tiles_per_row
    m_off = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    n_off = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    result = tl.full([BLOCK_M, BLOCK_N], float('-inf'), dtype=tl.float32)
    for c in range(0, C):
        ptr = X + (c * M + m_off)[:, None] * N + n_off[None, :]
        x = tl.load(ptr)
        x = tl.maximum(x, 0.0)  # relu
        # gelu (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
        x = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
        result = tl.maximum(result, x)
    out_ptr = Out + m_off[:, None] * N + n_off[None, :]
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        C, M, N = x.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_M = 64
        BLOCK_N = 128
        grid = ((M // BLOCK_M) * (N // BLOCK_N),)
        _relu_gelu_max_kernel[grid](x, out, C, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
