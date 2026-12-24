import torch
import torch.nn as nn
import triton
import triton.language as tl


# mish = x * sigmoid(x) = x * 1 / (1 + exp(-x)).
# tl.math.exp lowers to the math.exp intrinsic which honors the element dtype
# (no float32 libdevice clamp), matching torch F.mish for both fp32 and fp64.
@triton.jit
def _mish_kernel(X, Y, M, S, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs = pid_m * S + pid_s * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (M * S)
    v = tl.load(X + offs, mask=mask, other=0.0)
    y = v * (1.0 / (1.0 + tl.math.exp(-v)))
    tl.store(Y + offs, y, mask=mask)


# avg_pool1d(kernel_size=2, stride=2) on the contiguous mish buffer Y.
# Y has shape (M, S) == (M, 2*Sout); out[m, j] = 0.5 * (Y[m, 2j] + Y[m, 2j+1]).
# The mean-of-2 is a single fp32 addition (== torch's contiguous reduction order),
# then *0.5 mirrors the avg-pool divide.
@triton.jit
def _avgpool1d_kernel(Y, Out, Sout, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_so = tl.program_id(1)
    offs_so = pid_so * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_so < Sout
    base = pid_m * (2 * Sout)
    a = tl.load(Y + base + 2 * offs_so, mask=mask, other=0.0)
    b = tl.load(Y + base + 2 * offs_so + 1, mask=mask, other=0.0)
    r = 0.5 * (a + b)
    tl.store(Out + pid_m * Sout + offs_so, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, S = x.shape
        Sout = S // 2
        x = x.contiguous()
        y = torch.empty_like(x)
        out = torch.empty((M, Sout), device=x.device, dtype=x.dtype)
        BS = 128
        _mish_kernel[(M, triton.cdiv(S, BS))](x, y, M, S, BLOCK_SIZE=BS)
        _avgpool1d_kernel[(M, triton.cdiv(Sout, BS))](y, out, Sout, BLOCK_SIZE=BS)
        return out
