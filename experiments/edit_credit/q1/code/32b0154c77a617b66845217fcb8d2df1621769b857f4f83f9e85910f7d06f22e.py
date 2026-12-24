import torch
import triton
import triton.language as tl


@triton.jit
def _remainder_masked_fill_kernel(X, OUT, divide_by_f, mask_value_f, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    # torch.remainder(x, d) = x - d * floor(x / d)
    q = tl.floor(x / divide_by_f)
    r = x - divide_by_f * q
    # mask where remainder equals mask_value
    eq_mask = (r == mask_value_f) & mask
    # masked_fill: where eq_mask, set to 0
    zero = tl.zeros((), dtype=x.dtype)
    out = tl.where(eq_mask, zero, r)
    tl.store(OUT + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divide_by, mask_value):
        super().__init__()
        self.input_size = input_size
        self.divide_by = divide_by
        self.mask_value = mask_value

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        divide_by_f = float(self.divide_by)
        mask_value_f = float(self.mask_value)
        _remainder_masked_fill_kernel[grid](
            x, out,
            divide_by_f, mask_value_f,
            n_elements,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
