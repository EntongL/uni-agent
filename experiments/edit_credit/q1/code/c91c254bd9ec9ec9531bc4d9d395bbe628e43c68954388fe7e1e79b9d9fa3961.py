import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_trunc_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float64)
        # Compute mish in float64 to match reference precision at integer
        # truncation boundaries.
        # softplus: log(1 + exp(x)) = x + log(1 + exp(-|x|))
        ax = tl.abs(x)
        sp = x + tl.log(1.0 + tl.exp(-ax))
        # tanh, numerically stable via exp(-2*|x|)
        e = tl.exp(-2.0 * ax)
        tanh = tl.where(x >= 0, (1.0 - e) / (1.0 + e), -(1.0 - e) / (1.0 + e))
        mish = x * tanh
        # trunc toward zero
        res = tl.where(mish >= 0, tl.floor(mish), tl.ceil(mish))
        tl.store(y_ptr + idx, res.to(x_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        y = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _mish_trunc_kernel[grid](x, y, n_elements, BLOCK=BLOCK, num_warps=4)
        return y
