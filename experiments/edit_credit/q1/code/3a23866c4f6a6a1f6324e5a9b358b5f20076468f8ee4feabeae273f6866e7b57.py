import torch
import triton
import triton.language as tl

# tan is unavailable in this reduced Triton/sandbox build. The value fed to tan is
# always exactly 0.0 or 1.0 (from the elementwise ge comparison cast to float32), so
# tan(xf) == xf * tan(1.0). Use the correctly-rounded double constant for tan(1 radian).
_TAN1 = 1.5574077246548019  # math.tan(1.0)


@triton.jit
def _ge_tan_kernel(X, OUT, comparison_value, tan1_const, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    ge = (x >= comparison_value).to(tl.float32)   # exactly 0.0 or 1.0
    y = ge * tan1_const                            # tan(0)=0, tan(1)=tan1_const
    tl.store(OUT + offsets, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, comparison_value: float):
        super().__init__()
        self.comparison_value = comparison_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_tan_kernel[grid](x, out, self.comparison_value, _TAN1, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
