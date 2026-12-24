import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    # All ops run in fp32 (bf16/fp16/fp32 are the only dtypes this NPU Triton
    # backend allows; fp64 math is rejected).  exp/log run in fp32 and tl.exp
    # underflows cleanly to 0, so no saturation clamp is needed.
    x = tl.load(X + offs, mask=mask).to(tl.float32)
    # Mish = x * tanh(softplus(x)), softplus(x) = log(1 + exp(-|x|)) + max(x, 0).
    sp = tl.log(1.0 + tl.exp(-tl.abs(x))) + tl.maximum(x, 0.0)
    tanh_sp = tl.math.tanh(sp)
    mish = x * tanh_sp
    # F.hardsigmoid(x / 2.0) == clamp(0.2 * (x/2 + 3), 0, 1) == 0.2*(mish/2 + 3).
    hs = 0.2 * (mish * 0.5 + 3.0)
    hs = tl.minimum(tl.maximum(hs, 0.0), 1.0)
    tl.store(Y + offs, hs.to(tl.float32), mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x_flat = x.reshape(-1)
        N = x_flat.numel()
        out = torch.empty(N, dtype=torch.float32, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x_flat, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(orig_shape)
