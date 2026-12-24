import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(X, Y,
                    N, F, C,
                    BLOCK_N: tl.constexpr,
                    BLOCK_C: tl.constexpr):
    b = tl.program_id(0)
    c0 = tl.program_id(1) * BLOCK_C
    offs_c = c0 + tl.arange(0, BLOCK_C)

    x_base = X + b * (N * F) + offs_c
    y = tl.zeros((BLOCK_C,), dtype=tl.int1)
    for n in range(0, N):
        ptr = x_base + n * F
        xv = tl.load(ptr)
        ev = tl.math.erf(xv)
        y = y | (ev != 0)

    tl.store(Y + b * C + offs_c, y)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N, C = x.shape
        out = torch.empty((B, C), device=x.device, dtype=torch.bool)

        BLOCK_C = 32
        grid = (B, triton.cdiv(C, BLOCK_C))
        _erf_any_kernel[grid](x, out, N, N, C, BLOCK_N=N, BLOCK_C=BLOCK_C)
        return out
