import torch
import triton
import triton.language as tl


@triton.jit
def _ge_tan_kernel(X, OUT, comparison_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    ge = tl.ge(x, comparison_value)  # bool
    sel = tl.where(ge, 1.0, 0.0)
    y = tl.tan(sel)
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, comparison_value: float):
        super().__init__()
        self.comparison_value = comparison_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_tan_kernel[grid](x, out, self.comparison_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
