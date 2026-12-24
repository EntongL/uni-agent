import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_eq_masked_fill_kernel(
    X_ptr, OUT_ptr,
    divide_by_t, mask_value_t,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(X_ptr + offsets, mask=mask)
    # torch.remainder(a, b) = a - b * floor(a / b)
    div_f = tl.full((), divide_by_t, dtype=x.dtype)
    ms_f = tl.full((), mask_value_t, dtype=x.dtype)
    q = tl.floor(x / div_f)
    rem = x - q * div_f

    eq_mask = (rem == ms_f) & mask
    zero_val = tl.zeros((), dtype=x.dtype)
    out = tl.where(eq_mask, zero_val, rem)
    tl.store(OUT_ptr + offsets, out, mask=mask)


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
        BLOCK_SIZE = max(triton.next_power_of_2(n_elements), 1)
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_eq_masked_fill_kernel[grid](
            x, out,
            float(self.divide_by), float(self.mask_value),
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
