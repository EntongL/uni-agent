import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference operator (immutable):
#     x = F.mish(x)                  # mish(x) = x * sigmoid(x)
#     x = F.avg_pool1d(x, 2, 2)      # out[m, j] = 0.5 * (y[m, 2j] + y[m, 2j+1])
# x is a contiguous 2-D tensor of shape (M, S) with S even; out has shape (M, S // 2).
#
# The reference is executed by torch in fp32, so the candidate must reproduce the
# fp32 value of mish(x) at the atol/rtol tolerance (no fp64 headroom on the NPU).
# mish is computed with the standard elementwise form  x * sigmoid(x)  using
# tl.sigmoid, the well-tested libdevice sigmoid that matches torch's fp32 mish
# most closely; avg_pool1d's mean-of-2 is a single fp32 add followed by *0.5,
# mirroring torch's contiguous reduction order (y[m,2j] + y[m,2j+1]).
@triton.jit
def _mish_avgpool1d_kernel(X, Out, M, S, Sout, BLOCK_SIZE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_so = tl.program_id(1)
    offs_so = pid_so * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_so < Sout

    base = pid_m * S + 2 * (pid_so * BLOCK_SIZE)
    a = tl.load(X + base, mask=mask, other=0.0)
    b = tl.load(X + base + 1, mask=mask, other=0.0)
    # mish in fp32 via libdevice sigmoid, then avg-pool mean-of-2 (single add, then *0.5).
    ra = a * tl.sigmoid(a)
    rb = b * tl.sigmoid(b)
    r = 0.5 * (ra + rb)

    offs_out = pid_m * Sout + offs_so
    tl.store(Out + offs_out, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        M, S = x.shape
        Sout = S // 2
        x = x.contiguous()
        out = torch.empty((M, Sout), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 64
        grid = (M, triton.cdiv(Sout, BLOCK_SIZE))
        _mish_avgpool1d_kernel[grid](x, out, M, S, Sout, BLOCK_SIZE=BLOCK_SIZE)
        return out
