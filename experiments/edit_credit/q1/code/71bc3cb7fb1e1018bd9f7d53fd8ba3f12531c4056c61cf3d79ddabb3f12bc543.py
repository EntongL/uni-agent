import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_masked_fill_kernel(X, OUT, divide_by, mask_value, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # Compute remainder using floor division: rem = x - floor(x/div)*div
    div_f = tl.cast(divide_by, x.dtype)
    mask_val_f = tl.cast(mask_value, x.dtype)
    # torch.remainder(a, b) = a - b * floor(a / b)
    q = tl.floor(x / div_f)
    rem = x - div_f * q
    eq_mask = (rem == mask_val_f)
    result = tl.where(eq_mask, tl.zeros((), dtype=x.dtype), rem)
    tl.store(OUT + offsets, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by
        self.mask_value = mask_value

    def forward(self, x):
        x_orig = x
        out = torch.empty_like(x_orig)
        n_elements = x_orig.numel()
        x_flat = x_orig.reshape(-1)
        out_flat = out.reshape(-1)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_masked_fill_kernel[grid](
            x_flat, out_flat,
            self.divide_by, self.mask_value,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
