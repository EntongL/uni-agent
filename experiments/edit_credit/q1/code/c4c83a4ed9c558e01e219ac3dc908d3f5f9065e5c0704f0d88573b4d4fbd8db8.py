import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    mask_value,
    c,
    h,
    w,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    n_elements = c * h * w
    for off in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elements
        val = tl.load(x_ptr + idx, mask=mask, other=0.0)
        result = tl.where(val == mask_value, 0.0, val)
        tl.store(out_ptr + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        shape = list(x.shape)
        if self.dim < 0:
            self.dim += len(shape)
        if len(shape) == 1 or shape[self.dim] != 1:
            c, h, w = shape
        else:
            del shape[self.dim]
            c, h, w = shape
        out = torch.empty((c, h, w), device=x.device, dtype=x.dtype)
        n_elements = c * h * w
        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x,
            out,
            self.mask_value,
            c,
            h,
            w,
            BLOCK=BLOCK,
        )
        return out
