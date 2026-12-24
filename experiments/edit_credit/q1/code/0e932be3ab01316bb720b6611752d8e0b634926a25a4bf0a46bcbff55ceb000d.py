import torch
import triton
import triton.language as tl


@triton.jit
def _ge_tan_kernel(X, OUT, comparison_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offsets = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_offsets < n_elements
    x = tl.load(X + block_offsets, mask=block_mask)
    # torch.ge(x, comparison_value) -> bool, then .float() -> 1.0/0.0, then tan.
    ge_float = tl.where(x >= comparison_value, 1.0, 0.0).to(tl.float32)
    # tl.tan unavailable in this build; tan(theta) == sin(theta)/cos(theta).
    # theta here is only ever 0.0 or 1.0.
    y = tl.sin(ge_float) / tl.cos(ge_float)
    tl.store(OUT + block_offsets, y, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, comparison_value: float):
        super().__init__()
        self.comparison_value = comparison_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _ge_tan_kernel[grid](x, out, self.comparison_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
