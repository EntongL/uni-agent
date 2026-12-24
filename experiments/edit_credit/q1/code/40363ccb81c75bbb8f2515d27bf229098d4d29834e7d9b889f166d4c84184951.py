import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid(x):
    # explicit sigmoid in fp32 to match torch numerics closely
    return 1.0 / (1.0 + tl.exp(-x.to(tl.float32)))


@triton.jit
def _silu_sigmoid_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
    # Step 1: SiLU(x) = x * sigmoid(x)
    silu = x * _sigmoid(x)
    # Step 2: sigmoid(SiLU(x))
    out = _sigmoid(silu)
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        out = torch.empty_like(x_in)
        n_elements = x_in.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_sigmoid_kernel[grid](x_in, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
