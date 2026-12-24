import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_square_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x2 = x * x
    # SiLU(x2) = x2 * sigmoid(x2)
    # sigmoid(z) = 1 / (1 + exp(-z))
    z = x2
    sig = 1.0 / (1.0 + tl.exp(-z))
    res = z * sig
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _silu_square_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
