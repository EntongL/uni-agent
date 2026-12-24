import torch
import triton
import triton.language as tl


@triton.jit
def _floor_remainder_2_kernel(X_ptr, OUT_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X_ptr + offsets, mask=mask)
    fl = tl.floor(x)
    # PyTorch remainder(a, b) = a - b * floor(a / b), here b=2
    res = fl - 2.0 * tl.floor(fl / 2.0)
    tl.store(OUT_ptr + offsets, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _floor_remainder_2_kernel[grid](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
