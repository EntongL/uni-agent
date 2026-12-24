import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_clamp_xor_kernel(X, B1, B2, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    b1 = tl.load(B1 + offs, mask=mask)
    b2 = tl.load(B2 + offs, mask=mask)

    xc = tl.clamp(x, -1.0, 1.0)
    one = tl.where(xc == xc, 1.0, 0.0)
    t = one - xc * xc
    t = tl.maximum(t, 0.0)
    # acos(x) = 2*atan2(sqrt(1-x^2), 1+x), stable over [-1, 1]
    a = 2.0 * tl.math.atan2(tl.sqrt(t), one + xc)
    v = a + b1

    # IEEE-754 float32 -> int32 bit conversion (matches torch .type(torch.int32))
    vb = v.to(tl.int32, bitcast=True)
    neg = (vb < 0).to(tl.int32)
    bits = vb ^ (0x80000000 - (neg << 31))
    nan_mask = tl.where(v != v, 1, 0)
    bits = tl.where(nan_mask == 1, 0x7FC00000, bits)

    b2b = b2.to(tl.int32, bitcast=True)
    r = (bits ^ b2b).to(tl.float32, bitcast=True)
    tl.store(Y + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias1 = nn.Parameter(torch.randn(bias_shape))
        self.bias2 = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_clamp_xor_kernel[grid](x, self.bias1, self.bias2, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
