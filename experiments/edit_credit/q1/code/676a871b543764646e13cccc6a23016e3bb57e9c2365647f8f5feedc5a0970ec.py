import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _xor_int32_kernel(
    A, B, Out,
    BLOCK_SIZE: tl.constexpr,
):
    # Pure bit-wise XOR on int32 elements. This is the only custom operator in
    # the model and is kept in Triton as a real elementwise kernel. No
    # int<->float conversions happen here (the NPU backend mis-decodes a few
    # int32->float32 bit patterns into NaN), so we XOR the raw 32-bit values
    # and let torch perform the exact .int()/.float() casts on the same NPU as
    # the reference.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < tl.num_programs(0) * BLOCK_SIZE
    a = tl.load(A + offs, mask=mask)
    b = tl.load(B + offs, mask=mask)
    r = a ^ b
    tl.store(Out + offs, r, mask=mask)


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
        # forward (in-place running-stat update included) rather than a
        # hand-rolled Triton reduction.
        bn = self.batch_norm(x)
        # Exact integer casts (identical ops the reference performs), then the
        # pure bit-wise XOR implemented in Triton.
        a = bn.int()
        b = self.other.int()
        out = torch.empty_like(a)
        total = a.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _xor_int32_kernel[grid](a, b, out, BLOCK_SIZE=BLOCK_SIZE)
        return out.float()
