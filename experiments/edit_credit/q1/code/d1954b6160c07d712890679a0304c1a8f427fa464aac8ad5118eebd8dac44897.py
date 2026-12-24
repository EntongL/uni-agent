import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bitwise_xor_int32_kernel(
    A, B, Out,
    BLOCK_SIZE: tl.constexpr,
):
    # Pure elementwise bitwise XOR on int32 bit patterns.
    # A and B are the int32 views of the two float32 tensors (torch.Tensor
    # passed straight through; Triton sees the raw 4-byte int32 elements).
    # out[i] = float32(int32(a_bits[i]) ^ int32(b_bits[i])).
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
        _bitwise_xor_int32_kernel[grid](
            bn.view(torch.int32),
            other.view(torch.int32),
            out.view(torch.int32),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
