import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_avgpool1d_kernel(X, Out,
                           L, Lout,
                           BLOCK_L: tl.constexpr):
    b = tl.program_id(0)
    l0 = tl.program_id(1) * BLOCK_L

    offs = l0 + tl.arange(0, BLOCK_L)
    m = offs < Lout

    # Load as fp32 for the full-precision math; result is stored back in the
    # output dtype (matches reference F.mish -> F.avg_pool1d in fp32).
    x0 = tl.load(X + b * L + offs, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(X + b * L + offs + 1, mask=m, other=0.0).to(tl.float32)

    # Mish(x) = x * tanh(softplus(x)); softplus is numerically stable.
    sp0 = tl.where(x0 > 0, x0 + tl.log(1 + tl.exp(-x0)), tl.log(1 + tl.exp(x0)))
    sp1 = tl.where(x1 > 0, x1 + tl.log(1 + tl.exp(-x1)), tl.log(1 + tl.exp(x1)))

    # tanh via exp only (this backend lacks tl.tanh): tanh(u) = (e2-1)/(e2+1).
    e0 = tl.exp(2.0 * sp0)
    e1 = tl.exp(2.0 * sp1)
    t0 = (e0 - 1.0) / (e0 + 1.0)
    t1 = (e1 - 1.0) / (e1 + 1.0)

    m0 = x0 * t0
    m1 = x1 * t1

    # avg_pool1d(mish(x), kernel_size=2, stride=2): mean of each adjacent pair.
    out = (m0 + m1) * 0.5
    tl.store(Out + b * Lout + offs, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, L = x.shape
        Lout = L // 2
        x = x.contiguous()
        out = torch.empty((B, Lout), device=x.device, dtype=x.dtype)

        BLOCK_L = 64
        grid = (B, triton.cdiv(Lout, BLOCK_L))
        _mish_avgpool1d_kernel[grid](x, out, L, Lout, BLOCK_L=BLOCK_L)
        return out
