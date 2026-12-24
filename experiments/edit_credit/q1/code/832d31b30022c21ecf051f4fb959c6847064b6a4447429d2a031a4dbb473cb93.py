import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    FLOAT_MAX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    isinf = tl.abs(x) > FLOAT_MAX
    tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        out = torch.empty((1, n_elements), device=x.device, dtype=torch.bool)
        FLOAT_MAX = 3.4028234663852886e38
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _flatten_isinf_kernel[grid](x_flat, out, n_elements, FLOAT_MAX=FLOAT_MAX, BLOCK_SIZE=BLOCK_SIZE)
        return out
