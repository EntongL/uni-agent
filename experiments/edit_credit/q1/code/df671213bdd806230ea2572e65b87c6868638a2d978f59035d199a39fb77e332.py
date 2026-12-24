import torch
import triton
import triton.language as tl


@triton.jit
def _square_masked_fill_kernel(x_ptr, out_ptr, n_elements, mask_value, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprogs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        sq = x * x
        fill = sq < 0
        out = tl.where(fill, tl.full([BLOCK], mask_value, dtype=sq.dtype), sq)
        tl.store(out_ptr + idx, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _square_masked_fill_kernel[grid](
            x,
            out,
            n_elements,
            self.mask_value,
            BLOCK=BLOCK,
        )
        return out
