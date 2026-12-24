import torch
import triton
import triton.language as tl


@triton.jit
def _square_masked_fill_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    mask_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for offset in range(pid * BLOCK, n_elements, tl.num_programs(0) * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = x * x
        fill = y < 0
        y = tl.where(fill, mask_value, y)
        tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 1024
        grid = (256,)
        _square_masked_fill_kernel[grid](
            x,
            out,
            n,
            self.mask_value,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
