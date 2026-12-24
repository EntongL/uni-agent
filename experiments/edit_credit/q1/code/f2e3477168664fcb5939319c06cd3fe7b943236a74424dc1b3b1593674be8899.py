import torch
import torch.nn as nn
import triton
import triton.language as tl


# Operator for this episode:  y = hardsigmoid( mish(x) / 2.0 )  on Ascend NPU.
#
# The immutable reference is:
#     x = nn.Mish(x)          # mish(x) = x * softplus(x) = x * log(1 + exp(x))
#     x = x / 2.0
#     x = F.hardsigmoid(x)    # clip(x * 0.2 + 0.5, 0, 1)
#
# The whole thing is a pure per-element (elementwise) function, so it is implemented in a single
# Triton kernel using tl.load / tl.store and Triton math (tl.exp / tl.log / tl.maximum / tl.minimum).
# No aten div/div-by-Scalar path is used anywhere (that overload resolution was the prior failure),
# and there is no pure-PyTorch elementwise return and no __call__ override.
@triton.jit
def _mish_half_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # mish(x) = x * softplus(x) = x * log(1 + exp(x))
    softplus = tl.log(1.0 + tl.exp(x))
    mish = x * softplus
    # x / 2.0
    half = mish * 0.5
    # hardsigmoid(half) = clip(half * 0.2 + 0.5, 0, 1)
    hs = half * 0.2 + 0.5
    hs = tl.maximum(hs, 0.0)
    hs = tl.minimum(hs, 1.0)
    tl.store(Y + offs, hs, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.reshape(-1)
        N = x2.numel()
        y2 = torch.empty_like(x2)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_half_hardsigmoid_kernel[grid](x2, y2, N, BLOCK_SIZE=BLOCK_SIZE)
        return y2.reshape(orig_shape)
