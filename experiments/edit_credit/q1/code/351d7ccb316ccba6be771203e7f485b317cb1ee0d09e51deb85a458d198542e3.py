import torch
import triton
import triton.language as tl


@triton.jit
def _nonzero_multiply_zeros_like_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    multiplier,
    BLOCK_SIZE: tl.constexpr,
):
    # One program processes the whole flattened tensor in tiles.
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    vals = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    nonzero = vals != 0
    multiplied = vals * multiplier
    result = tl.where(nonzero, multiplied, 0.0)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier: float):
        super().__init__()
        self.multiplier = multiplier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.view(-1)
        n_elements = x_flat.numel()
        out = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _nonzero_multiply_zeros_like_kernel[grid](
            x_flat,
            out,
            n_elements,
            self.multiplier,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out.view_as(x)
