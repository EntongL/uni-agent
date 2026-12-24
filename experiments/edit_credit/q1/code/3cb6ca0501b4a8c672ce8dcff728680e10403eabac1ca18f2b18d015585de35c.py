import torch
import triton
import triton.language as tl


@triton.jit
def _eq_where_clamp_kernel(x_ptr, y_ptr, out_ptr, threshold, n_elements,
                           BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0)
    block_off = block_start * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    block_mask = block_off < n_elements

    x = tl.load(x_ptr + block_off, mask=block_mask)
    y = tl.load(y_ptr + block_off, mask=block_mask)

    equal = x == y
    sel = tl.where(equal, x, y)
    res = tl.where(sel < threshold, sel, threshold)

    tl.store(out_ptr + block_off, res, mask=block_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _eq_where_clamp_kernel[grid](x, y, out, self.threshold, n_elements,
                                     BLOCK_SIZE=BLOCK_SIZE)
        return out
