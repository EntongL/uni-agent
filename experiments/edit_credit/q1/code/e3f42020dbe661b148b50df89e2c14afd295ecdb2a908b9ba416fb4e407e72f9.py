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
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        sq = x * x
        result = tl.where(sq < 0, mask_value, sq)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 256
        grid = (256,)
        _square_masked_fill_kernel[grid](
            x,
            out,
            n_elements,
            self.mask_value,
            BLOCK=BLOCK,
        )
        return out
