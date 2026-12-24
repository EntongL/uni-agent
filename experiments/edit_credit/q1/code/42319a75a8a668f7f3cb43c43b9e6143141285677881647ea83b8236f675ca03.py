import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_prod_kernel(X, OUT, H, W, W_H, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // W
    c = pid % W

    offs = tl.arange(0, BLOCK_H)
    h_mask = offs < H
    ptrs = X + (b * W_H + c) + offs * H
    x = tl.load(ptrs, mask=h_mask, other=0.0)

    # Standard mish: x * tanh(softplus(x)), computed stably.
    softplus = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    e = tl.exp(2.0 * softplus)
    mish = x * (e - 1.0) / (e + 1.0)

    # Direct product over the H axis via tl.prod.
    res = tl.prod(mish, axis=0)
    tl.store(OUT + b * W + c, res)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, W), dtype=x.dtype, device=x.device)
        BLOCK_H = triton.next_power_of_2(H)
        _mish_prod_kernel[(B * C,)](x, out, H, W, W * H, BLOCK_H)
        return out
