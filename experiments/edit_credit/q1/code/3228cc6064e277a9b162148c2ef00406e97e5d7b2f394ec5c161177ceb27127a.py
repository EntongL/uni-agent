import torch
import triton
import triton.language as tl


@triton.jit
def _ge_tan_kernel(X, OUT, cv, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offs = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block_offs < n_elements
    x = tl.load(X + block_offs, mask=mask)
    ge = tl.ge(x, cv)
    xf = tl.where(ge, 1.0, 0.0)
    res = tl.tan(xf)
    tl.store(OUT + block_offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, comparison_value: float):
        super().__init__()
        self.comparison_value = comparison_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_tan_kernel[grid](x, out, self.comparison_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
