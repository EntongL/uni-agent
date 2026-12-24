import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_masked_fill_kernel(
    X_ptr, OUT_ptr,
    divide_by, mask_value,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    # Compute remainder: torch.remainder(x, d) = x - d * floor(x / d)
    # For positive x and positive d, this is equivalent to x % d
    q = tl.floor(x / divide_by)
    rem = x - divide_by * q
    # masked_fill: where rem == mask_value, set to 0
    eq_mask = (rem == mask_value)
    result = tl.where(eq_mask, tl.zeros_like(rem), rem)
    tl.store(OUT_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = float(divide_by)
        self.mask_value = float(mask_value)

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_masked_fill_kernel[grid](
            x, out,
            self.divide_by, self.mask_value,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
