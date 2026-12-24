import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isin_prelu_kernel(
    x_ptr, out_ptr, isin_ptr, alpha_ptr,
    num_elements, num_isin,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid = tl.program_id(0)
    alpha = tl.load(alpha_ptr)
    for base in range(pid * BLOCK, num_elements, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < num_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        result = tl.where(x > 0, x, alpha * x)
        for i in range(num_isin):
            v = tl.load(isin_ptr + i)
            result = tl.where(x == v, 0.0, result)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_channels, included_values, alpha_value):
        super().__init__()
        self.isin_values = torch.tensor(included_values, dtype=torch.float32)
        self.alpha = torch.tensor(alpha_value, dtype=torch.float32)
        self.num_isin = len(included_values)

    def forward(self, x):
        out = torch.empty_like(x)
        num_elements = x.numel()
        isin_dev = self.isin_values.to(x.device)
        alpha_dev = self.alpha.to(x.device)
        BLOCK = 1024
        grid = (256,)
        _isin_prelu_kernel[grid](
            x, out, isin_dev, alpha_dev,
            num_elements, self.num_isin,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
