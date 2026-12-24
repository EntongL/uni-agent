import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_masked_fill_kernel(
    x_ptr, out_ptr,
    divide_by, mask_value,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    # Perform integer-like remainder on float tensors matching torch.remainder semantics
    # torch.remainder for floats: fmod-like but with sign of divisor
    # For positive divisor: result = x - floor(x / divide_by) * divide_by
    db = tl.full((), divide_by, dtype=x.dtype)
    mv = tl.full((), mask_value, dtype=x.dtype)
    rem = x - tl.floor(x / db) * db
    # masked_fill: where rem == mask_value, set to 0
    eq_mask = (rem == mv)
    result = tl.where(eq_mask, tl.zeros((), dtype=x.dtype), rem)
    tl.store(out_ptr + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_masked_fill_kernel[grid](
            x, out,
            self.divide_by, self.mask_value,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
