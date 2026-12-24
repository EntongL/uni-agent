import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_gelu_kernel(x, out,
                      M, N,
                      BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    base = x + row * N
    acc = tl.zeros((BLOCK_N,), dtype=x.dtype)
    for start in tl.range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        acc += tl.load(base + cols, mask=mask)
    mean = tl.sum(acc) / N
    # exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    gelu = 0.5 * mean * (1 + tl.math.erf(mean / sqrt2))
    tl.store(out + row, gelu)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        M, N = x.shape
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_N = min(triton.next_power_of_2(N), 1024)
        _mean_gelu_kernel[(M,)](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
