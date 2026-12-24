import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_eq_masked_fill_kernel(
    X_IN, X_OUT,
    divide_by, mask_value,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask_off = offsets < n_elements

    x = tl.load(X_IN + offsets, mask=mask_off)

    # torch.remainder(x, d) = x - floor(x / d) * d
    d = tl.full((), divide_by, dtype=x.dtype)
    xdiv_d = x / d
    floored = tl.floor(xdiv_d)
    r = x - floored * d

    # mask = (r == mask_value)
    mv = tl.full((), mask_value, dtype=x.dtype)
    eq_mask = (r == mv)

    # masked_fill: where eq_mask, set 0, else r
    zero = tl.zeros_like(r)
    result = tl.where(eq_mask, zero, r)

    tl.store(X_OUT + offsets, result, mask=mask_off)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        x_out = torch.empty_like(x)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

        _remainder_eq_masked_fill_kernel[grid](
            x, x_out,
            float(self.divide_by), float(self.mask_value),
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return x_out
