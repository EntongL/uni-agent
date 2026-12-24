import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(
    x_ptr,
    out_ptr,
    mask_value,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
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
        dim = self.dim
        if dim < 0:
            dim += len(shape)
        if dim >= 0 and dim < len(shape) and shape[dim] == 1:
            out_shape = shape[:dim] + shape[dim + 1:]
        else:
            out_shape = shape
        out = torch.empty(tuple(out_shape), device=x.device, dtype=x.dtype)
        n_elements = out.numel()
        BLOCK = 1024
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x,
            out,
            self.mask_value,
            n_elements,
            BLOCK=BLOCK,
        )
        return out
