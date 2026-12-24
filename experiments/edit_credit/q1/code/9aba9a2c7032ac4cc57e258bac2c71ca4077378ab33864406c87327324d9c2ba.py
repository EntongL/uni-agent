import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, Out, HW, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * HW
    acc = tl.full((BLOCK_SIZE,), 1.0, dtype=X.dtype.element_ty)
    for i in range(0, HW, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        x = tl.load(base + offs, mask=mask, other=0.0)
        # Mish: x * tanh(softplus(x)) ; tanh(s) = 2*sigmoid(2s) - 1
        t = tl.math.exp(-x)
        tanh_sp = (2.0 / (1.0 + t) - 1.0)
        mish = x * tanh_sp
        mish = tl.where(mask, mish, 1.0)
        acc = acc * mish
    out = tl.sum(acc, axis=0)
    tl.store(Out + pid, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, C, W), device=x.device, dtype=x.dtype)
        N = B * C * W
        grid = (N,)
        _mish_prod_kernel[grid](x, out, HW, BLOCK_SIZE=32)
        return out
