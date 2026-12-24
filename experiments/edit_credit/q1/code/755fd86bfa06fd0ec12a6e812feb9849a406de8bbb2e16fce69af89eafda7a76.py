import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _linspace_tan_kernel(out_ptr, N, BLOCK_SIZE: tl.constexpr):
    """Compute tan(linspace(0, 1, N)) into out (a 1D tensor of length N).

    linspace(0, 1, N)[i] = i / (N - 1) for N > 1, else 0.0.
    tan is computed as sin(x) / cos(x) since tl.tan is unavailable.
    """
    start = tl.program_id(0) * BLOCK_SIZE
    offs = start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    denom = tl.where(N > 1, N - 1, 1)
    step = 1.0 / denom
    x = offs.to(tl.float32) * step
    # tan(x) = sin(x) / cos(x)
    val = tl.sin(x) / tl.cos(x)

    tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        N = x.size(1)
        out = torch.empty((N,), device=x.device, dtype=torch.float32)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _linspace_tan_kernel[grid](out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
