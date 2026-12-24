import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _xor_bit_kernel(
    Y, O,
    M,
    BLOCK: tl.constexpr,
):
    """Fused float32 bit-pattern cast + bitwise_xor + float32.

    Each program handles one contiguous block of ``BLOCK`` elements and performs
    the elementwise work in registers.  PyTorch's ``torch.bitwise_xor`` on
    integer tensors operates on the raw 32-bit patterns of the operands, so the
    float32 BatchNorm result and the float32 ``other`` are reinterpreted as int32
    (a pure bit reinterpret, no rounding or saturation), XORed, then
    reinterpreted back to float32.
    """
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < M

    y = tl.load(Y + off, mask=mask)
    o = tl.load(O + off, mask=mask)

    # PyTorch bitwise_xor on integer tensors operates on the raw 32-bit pattern
    # of the operands; keep float32 and reinterpret as int32 (no rounding/saturation).
    res = (y.to(tl.int32, bitcast=True) ^ o.to(tl.int32, bitcast=True)).to(tl.float32, bitcast=True)

    tl.store(Y + off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        # BatchNorm2d in inference mode.  Using PyTorch's own F.batch_norm makes
        # the normalized float32 result bitwise-equal to the reference's
        # nn.BatchNorm2d (which is itself F.batch_norm), so the subsequent
        # float32 bit-pattern XOR below matches the reference exactly.
        y = F.batch_norm(
            x,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            training=False,
            momentum=self.batch_norm.momentum,
            eps=self.batch_norm.eps,
        )

        M = y.numel()
        BLOCK = 1024
        grid = (triton.cdiv(M, BLOCK),)
        _xor_bit_kernel[grid](y, self.other, M, BLOCK=BLOCK)
        return y
