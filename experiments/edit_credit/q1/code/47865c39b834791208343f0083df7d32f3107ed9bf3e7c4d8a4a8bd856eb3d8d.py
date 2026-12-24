import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(X, Out, Total, mask_value, BLOCK: tl.constexpr):
    # X and Out are contiguous; the dim-0 squeeze of (16,3,256,256) is a
    # contiguous view over the same storage, so elementwise processing of the
    # raw data is exactly the squeezed tensor.
    start = tl.program_id(0) * BLOCK
    step = tl.num_programs(0) * BLOCK
    for base in range(start, Total, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < Total
        x = tl.load(X + offs, mask=mask, other=0.0)
        eq = x == mask_value
        y = tl.where(eq, 0.0, x)
        tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        # Build the squeezed output shape without using torch.squeeze.
        shape = list(x.shape)
        if self.dim < 0:
            self.dim += x.dim()
        if shape[self.dim] == 1:
            del shape[self.dim]
        out = torch.empty(shape, device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK = 4096
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out, total, self.mask_value, BLOCK=BLOCK
        )
        return out
