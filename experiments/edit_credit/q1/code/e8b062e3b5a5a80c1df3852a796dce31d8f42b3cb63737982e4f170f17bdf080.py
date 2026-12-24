import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)

    # Mish(x) = x * tanh(softplus(x))
    # numerically stable softplus: max(x,0) + ln(1 + exp(-|x|))
    ax = tl.abs(x)
    sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-ax))
    # stable tanh(sp): for large sp, tanh(sp) -> 1; else 1 - 2/(e^{2sp}+1)
    big = sp >= 20.0
    e2 = tl.exp(2.0 * sp)
    tanh_small = 1.0 - 2.0 / (e2 + 1.0)
    tanh_sp = tl.where(big, 1.0, tanh_small)
    mish = x * tanh_sp

    # / 2.0 then Hardsigmoid(y) = clamp(0.2*y + 0.5, 0, 1)
    hs = 0.1 * mish + 0.5
    hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)

    tl.store(Y + offsets, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return y
