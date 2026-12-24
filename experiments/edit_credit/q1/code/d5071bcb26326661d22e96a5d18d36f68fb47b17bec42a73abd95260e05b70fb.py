import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_and_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    # GELU (erf form)
    sqrt_half = tl.sqrt(0.5)
    gelu = x * 0.5 * (1.0 + tl.erf(x * sqrt_half))
    # logical_and: both operands nonzero
    result = (gelu != 0) & (y != 0)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_and_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
