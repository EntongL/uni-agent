import torch
import triton
import triton.language as tl


@triton.jit
def _squeeze_eq_masked_fill_kernel(x_ptr, out_ptr, mask_value, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for base in range(pid * BLOCK, numel, num_progs * BLOCK):
        idx = base + tl.arange(0, BLOCK)
        mask = idx < numel
        val = tl.load(x_ptr + idx, mask=mask)
        res = tl.where(val == mask_value, 0.0, val)
        tl.store(out_ptr + idx, res, mask=mask)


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
        _squeeze_eq_masked_fill_kernel[grid](x, out, self.mask_value, numel, BLOCK=BLOCK)
        return out
