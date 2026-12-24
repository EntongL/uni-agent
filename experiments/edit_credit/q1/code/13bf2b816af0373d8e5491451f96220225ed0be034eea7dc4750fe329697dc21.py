import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu_lt_kernel(x_ptr, out_ptr, n_elements, input_size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    # GELU (erf form): 0.5 * x * (1 + erf(x / sqrt(2)))
    sqrt2 = tl.sqrt(2.0)
    gelu = 0.5 * x * (1.0 + tl.math.erf(x / sqrt2))
    result = tl.where(gelu < input_size, 1, 0)
    tl.store(out_ptr + offs, result.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _gelu_lt_kernel[grid](
            x, out, n_elements, self.input_size, BLOCK=BLOCK
        )
        return out
