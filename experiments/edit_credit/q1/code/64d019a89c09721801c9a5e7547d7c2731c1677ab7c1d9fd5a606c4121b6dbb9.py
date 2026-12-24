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
    # compute remainder: torch.remainder(x, d) = x - d * floor(x / d)
    db = tl.full((), divide_by, dtype=x.dtype)
    q = tl.floor(x / db)
    r = x - db * q
    # masked_fill: where r == mask_value, set 0
    mv = tl.full((), mask_value, dtype=x.dtype)
    is_eq = (r == mv)
    result = tl.where(is_eq, tl.zeros((), dtype=x.dtype), r)
    tl.store(OUT + offsets, result, mask=mask)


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
        _remainder_masked_fill_kernel[grid](x, out, self.divide_by, self.mask_value, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
