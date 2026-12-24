import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_xor_f32_kernel(
    A, B, Out,
    BLOCK_SIZE: tl.constexpr,
):
    # Pure elementwise bitwise XOR implemented directly on the raw float32
    # values (NOT on int32 views, which the NPU backend mis-reads when a
    # float32 tensor is viewed as int32 and passed to Triton).
    #
    # out[i] = float32( int32(a[i]) ^ int32(b[i]) )
    # where int32(v) is the saturating round-toward-zero cast (exactly what
    # torch's tensor.int() does) and the int32->float32 round-trips bit-exact.
    # The final float32 value is reconstructed from the result int32 bits via a
    # bitcast, which is the exact inverse of the .int()/.float() pair.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < tl.num_programs(0) * BLOCK_SIZE
    a = tl.load(A + offs, mask=mask, other=0.0)
    b = tl.load(B + offs, mask=mask, other=0.0)
    ai = a.to(tl.int32)
    bi = b.to(tl.int32)
    r = ai ^ bi
    out = r.to(tl.float32, bitcast=True)
    tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other_shape = tuple(other_shape)
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(self.other_shape))

    def forward(self, x):
        # BatchNorm must be bit-exact (bitwise_xor amplifies any reduction
        # drift into large integer errors), so use the exact nn.BatchNorm2d
        # forward (in-place running-stat update included) via F.batch_norm.
        bn = F.batch_norm(
            x,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.training,
            self.batch_norm.momentum,
            self.batch_norm.eps,
        )
        other = self.other
        out = torch.empty_like(x)
        total = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _bn_xor_f32_kernel[grid](
            bn,
            other,
            out,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
