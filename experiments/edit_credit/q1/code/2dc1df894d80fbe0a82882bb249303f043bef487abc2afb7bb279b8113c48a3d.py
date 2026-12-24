import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_cos_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    # GELU (erf form, matches nn.GELU()): 0.5 * x * (1 + erf(x / sqrt(2)))
    gelu = 0.5 * x * (1.0 + tl.erf(x * 0.70710678118654752440))
    result = tl.cos(gelu)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_cos_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
