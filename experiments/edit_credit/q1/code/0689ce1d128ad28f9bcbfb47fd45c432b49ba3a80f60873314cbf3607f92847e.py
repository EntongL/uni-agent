import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_trunc_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK
    for start in range(base, n_elements, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # softplus: max(x,0) - log(1 + exp(-|x|))
        softplus = tl.maximum(x, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(x)))
        # tanh = 2/(1+exp(-2z)) - 1
        e = tl.exp(-2.0 * softplus)
        tanh_z = 2.0 / (1.0 + e) - 1.0
        mish = x * tanh_z
        # trunc toward zero: floor(|mish|) * sign(mish)
        # copysign(1, mish) is exactly +1.0 (or -1.0) and mish==0 gives +1.0
        y = tl.floor(tl.abs(mish)) * tl.copysign(1.0, mish)
        tl.store(y_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (256,)
        _mish_trunc_kernel[grid](x, y, n_elements, BLOCK=BLOCK)
        return y
