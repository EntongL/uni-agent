import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(X, Out, Total, mask_value, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    step = tl.num_programs(0) * BLOCK
    for base in range(start, Total, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < Total
        x = tl.load(X + offs, mask=mask, other=0.0)
        eq = tl.abs(x - mask_value) < 1e-6
        y = tl.where(eq, 0.0, x)
        tl.store(Out + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, dim):
        super().__init__()
        self.mask_value = mask_value
        self.dim = dim

    def forward(self, x):
        x = torch.squeeze(x, dim=self.dim)
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 4096
        grid = (256,)
        _squeeze_eq_masked_fill_kernel[grid](
            x, out, total, self.mask_value, BLOCK=BLOCK
        )
        return out
