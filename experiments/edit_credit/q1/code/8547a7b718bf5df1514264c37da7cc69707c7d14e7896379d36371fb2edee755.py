import torch
import triton
import triton.language as tl


@triton.jit
def _eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    mask_value,
    numel,
    BLOCK: tl.constexpr,
):
    num_prog = tl.num_programs(0)
    pid = tl.program_id(0)

    for base in range(pid * BLOCK, numel, num_prog * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        valid = offs < numel
        x = tl.load(x_ptr + offs, mask=valid, other=0.0)
        mask = tl.where(valid, x == mask_value, False)
        y = tl.where(mask, 0.0, x)
        tl.store(out_ptr + offs, y, mask=valid)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (256,)
        _eq_masked_fill_kernel[grid](
            x,
            out,
            self.mask_value,
            numel,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
