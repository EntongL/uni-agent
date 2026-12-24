import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flatten_isinf_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    isinf = tl.isinf(x)
    tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_shape = (1, -1) if x.dim() > 1 else x.shape
        out = torch.empty(out_shape, device=x.device, dtype=torch.bool)
        x_flat = x.reshape(-1)
        n_elements = x_flat.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _flatten_isinf_kernel[grid](x_flat, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
