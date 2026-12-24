import torch
import triton
import triton.language as tl


@triton.jit
def _ge_tan_kernel(X, OUT, comparison_value, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_offset = block_start * BLOCK_SIZE
    block_mask = block_offset < n_elements
    block_ptr = X + block_offset
    x = tl.load(block_ptr, mask=block_mask)
    ge_res = x >= comparison_value
    # bool -> float: True=1.0, False=0.0
    fv = ge_res.to(tl.float32)
    res = tl.tan(fv)
    out_ptr = OUT + block_offset
    tl.store(out_ptr, res, mask=block_mask)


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
