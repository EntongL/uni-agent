import torch
import triton
import triton.language as tl


@triton.jit
def _square_masked_fill_kernel(x_ptr, out_ptr, mask_value, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n_programs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, n_programs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        xs = x * x
        fill = xs < 0
        xs = tl.where(fill, mask_value.to(xs.dtype), xs)
        tl.store(out_ptr + idx, xs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value):
        super().__init__()
        self.mask_value = mask_value

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (256,)
        BLOCK = 1024
        _square_masked_fill_kernel[grid](
            x, out, self.mask_value, n_elements, BLOCK=BLOCK
        )
        return out
