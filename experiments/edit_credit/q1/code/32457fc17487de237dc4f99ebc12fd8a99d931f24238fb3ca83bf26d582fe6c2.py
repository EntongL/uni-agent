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
    # GELU (tanh approximation is close, but use the exact erf-based form)
    # gelu(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    erf_val = tl.erf(x / sqrt2)
    gelu_x = x * 0.5 * (1.0 + erf_val)
    result = tl.logical_and(gelu_x, y)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_and_kernel[grid](x, y, out, n_elements, BLOCK=BLOCK)
        return out
