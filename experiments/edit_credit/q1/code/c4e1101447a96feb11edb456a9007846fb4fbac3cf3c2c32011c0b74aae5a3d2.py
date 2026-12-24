import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_where_kernel(x_ptr, out_ptr, n_elements, condition, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x - 1.0)  # expm1(x) = exp(x) - 1
    y = tl.exp(x) - 1.0
    result = tl.where(y > condition, y, tl.zeros_like(y))
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size: int, condition: int):
        super().__init__()
        self.condition = condition

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _expm1_where_kernel[grid](x, out, n_elements, self.condition, BLOCK=BLOCK)
        return out
