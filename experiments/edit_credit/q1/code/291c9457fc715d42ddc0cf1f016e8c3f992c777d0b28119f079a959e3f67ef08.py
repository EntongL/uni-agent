import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    divide_by,
    mask_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    # Compute remainder
    div_f = tl.full((), divide_by, dtype=x.dtype)
    rem = tl.math.fmod(x, div_f)
    # For positive values this is same as torch.remainder; handle sign like torch.remainder
    # torch.remainder: result has same sign as divisor. fmod has same sign as dividend.
    # Since divisor is positive scalar here, adjust:
    # torch.remainder(a, b) = fmod(a, b) + b * (fmod(a,b) < 0)  when b > 0
    corr = tl.where(rem < 0, div_f, tl.zeros_like(rem))
    rem = rem + corr

    # Masked fill: where rem == mask_value, set to 0
    mv_f = tl.full((), mask_value, dtype=x.dtype)
    eq_mask = (rem == mv_f) & mask
    result = tl.where(eq_mask, tl.zeros_like(rem), rem)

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
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _remainder_eq_masked_fill_kernel[grid](
            x, out, n_elements,
            self.divide_by, self.mask_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
