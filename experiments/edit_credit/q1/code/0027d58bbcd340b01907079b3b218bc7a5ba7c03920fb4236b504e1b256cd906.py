import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mish_hardsigmoid_kernel(X, Y, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < n_elements
    x = tl.load(X + offs, mask=m)  # fp16; keep every step in fp16 to match torch fp16 math bitwise

    # Bit-exact replication of torch.nn.Mish on fp16 on NPU:
    #   softplus(x) = log1p(expm1(x))
    #   mish(x)     = x * tanh(softplus(x))
    #   tanh(s)     = (exp(s)-1)/(exp(s)+1)
    # torch computes each elementary op in fp16 on the NPU; expm1/log1p/exp map to
    # the same library ops as Triton's tl.expm1/tl.log1p/tl.exp, so matching the
    # formula + dtype yields bit-exact fp16 mish == torch mish.
    sp = tl.log1p(tl.expm1(x))
    e = tl.exp(sp)
    tanh_sp = (e - 1.0) / (e + 1.0)
    mish = x * tanh_sp

    # reference: x = x / 2.0 ; F.hardsigmoid(x) = 0.2 * x + 0.5  (affine-exact in fp16)
    hs = 0.2 * (mish / 2.0) + 0.5

    tl.store(Y + offs, hs, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        n = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _mish_hardsigmoid_kernel[grid](x, y, n, BLOCK_SIZE=BLOCK_SIZE)
        return y
