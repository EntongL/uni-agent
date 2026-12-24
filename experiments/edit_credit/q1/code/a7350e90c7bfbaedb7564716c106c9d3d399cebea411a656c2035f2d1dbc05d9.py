import torch
import triton
import triton.language as tl


@triton.jit
def _mask_eq_fill_4d_kernel(x_ptr, out_ptr, mask_value, BLOCK: tl.constexpr):
    # Input is 4D (N,C,H,W) contiguous; output is the same logical elements
    # (no axis has size 1 in this operator), so total element count is identical.
    total = tl.num_programs(0) * 0  # placeholder to keep compiler happy
    n = tl.cdiv(0, 1)  # unused
    # We pass total via a scalar; loop tiles.
    pass


@triton.jit
def _mask_eq_fill_kernel(x_ptr, out_ptr, mask_value, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for base in range(pid * BLOCK, total, num * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        m = idx < total
        x = tl.load(x_ptr + idx, mask=m, other=0.0)
        out = tl.where(x == mask_value, 0.0, x)
        tl.store(out_ptr + idx, out, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        shape = x.shape
        # Determine output shape after squeeze(dim)
        out_shape = tuple(s for i, s in enumerate(shape) if i != self.dim)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        total = out.numel()
        BLOCK = 1024
        grid = (256,)
        _mask_eq_fill_kernel[grid](
            x, out, self.mask_value, total, BLOCK=BLOCK,
        )
        return out
