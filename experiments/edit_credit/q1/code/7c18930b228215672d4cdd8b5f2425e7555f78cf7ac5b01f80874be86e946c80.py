import torch
import torch.nn as nn
import triton
import triton.language as tl

_LOG2E: tl.constexpr = 1.4426950408889634  # log2(e)
_LN2: tl.constexpr = 0.6931471805599453  # ln(2)


@triton.jit
def _mish_trunc_kernel(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base = pid * BLOCK
    for start in range(base, n_elements, nprog * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask)
        # softplus = ln(1 + exp(x)) = x + ln(1 + exp(-x))  (accurate for x>0)
        # compute ln(1+exp(-x)) via exp2: ln(1+e^{-x}) = log2(1+exp2(-x*log2e)) * ln2
        negx = -x * _LOG2E
        one_plus = 1.0 + tl.exp2(negx)
        softplus = x + tl.log2(one_plus) * _LN2
        # tanh(z) = (e^{2z} - 1)/(e^{2z} + 1)
        t = tl.exp(2.0 * softplus)
        tanh_z = (t - 1.0) / (t + 1.0)
        mish = x * tanh_z
        # trunc toward zero; mish==0 yields +0.0 (matches torch.trunc)
        y = tl.where(mish > 0, tl.floor(mish), tl.ceil(mish))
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
