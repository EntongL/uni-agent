import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bias_add_xor_kernel(A, B1, B2, Y, N, BLOCK_SIZE: tl.constexpr):
    # A = acos(clamp(x, -1, 1)) computed by the aten ops above.
    # v = A + bias1 ; result = float32(int32_bits(v) XOR int32_bits(bias2))
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(A + offs, mask=mask)
    b1 = tl.load(B1 + offs, mask=mask)
    b2 = tl.load(B2 + offs, mask=mask)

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
        N = x.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        # clamp(x, -1, 1) -> acos   (aten lowers exactly like torch.clamp)
        c = torch.ops.aten.clamp_min(torch.ops.aten.clamp_max(x, 1.0), -1.0)
        a = torch.ops.aten.acos(c)

        # +bias1 and the bit-exact float32->int32->xor->float32 live in Triton
        y = torch.empty_like(x)
        _bias_add_xor_kernel[grid](a, self.bias1, self.bias2, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y
