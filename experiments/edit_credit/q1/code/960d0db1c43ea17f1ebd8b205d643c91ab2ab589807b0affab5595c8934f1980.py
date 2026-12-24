import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sigmoid_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    # tanh(x) = (e^x - e^-x) / (e^x + e^-x); stable via sign/|x| with expm1
    ax = tl.abs(x)
    # tanh stable: sign(x) * (1 - 2/(e^{2ax}+1))
    e = tl.exp(2.0 * ax)
    t = 1.0 - 2.0 / (e + 1.0)
    t = tl.where(x < 0.0, -t, t)
    # sigmoid(t) = 1 / (1 + e^-t) = 1/(1+e^{-t}); stable
    ts = tl.abs(t)
    et = tl.exp(-ts)
    sig = 1.0 / (1.0 + et)
    sig = tl.where(t < 0.0, 1.0 - sig, sig)
    tl.store(y_ptr + offs, sig, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _tanh_sigmoid_kernel[grid](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
