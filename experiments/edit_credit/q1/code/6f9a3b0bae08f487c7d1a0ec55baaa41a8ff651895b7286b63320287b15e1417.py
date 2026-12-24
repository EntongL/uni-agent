import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    X, O,
    mean_ptr, var_ptr,
    weight_ptr, bias_ptr,
    N, C, HW,
    eps,
    BLOCK: tl.constexpr,
):
    """Fused BatchNorm2d (inference) + float32 bit-pattern cast + bitwise_xor + float32.

    Each program handles one (n, c) spatial slice of length HW and performs the
    elementwise work in registers.  The BatchNorm normalization uses the canonical
    ``mul_recip`` reduction order ``(x - mean) * (1 / sqrt(var + eps)) * w + b``
    (the same order the reference BatchNorm uses), which is NaN-safe: with
    ``var >= 0`` the reciprocal is finite and no ``inf * 0`` arises.  PyTorch's
    ``torch.bitwise_xor`` on integer tensors operates on the raw 32-bit patterns
    of the operands, so the float32 BatchNorm result and the float32 ``other`` are
    reinterpreted as int32 (a pure bit reinterpret, no rounding or saturation),
    XORed, then reinterpreted back to float32.
    """
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C

    base = X + ((n * N) + c) * HW
    off = tl.arange(0, BLOCK)
    mask = off < HW

    x = tl.load(base + off, mask=mask)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)

    # Canonical BatchNorm reduction order (matches the reference BN, NaN-safe).
    y = (x - mean) * (1.0 / tl.sqrt(var + eps)) * w + b

    # PyTorch bitwise_xor on integer tensors operates on the raw 32-bit pattern
    # of the operands; keep float32 and reinterpret as int32 (no rounding/saturation).
    ib = y.to(tl.int32, bitcast=True)
    ob = tl.load(O + ((n * N) + c) * HW + off, mask=mask).to(tl.int32, bitcast=True)
    res = (ib ^ ob).to(tl.float32, bitcast=True)

    tl.store(base + off, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        eps = float(self.batch_norm.eps)
        weight = self.batch_norm.weight
        bias = self.batch_norm.bias
        running_mean = self.batch_norm.running_mean
        running_var = self.batch_norm.running_var
        other = self.other

        N, C, H, W = x.shape
        HW = H * W
        M = N * C

        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(HW)
        _bn_xor_kernel[(M,)](
            x, other,
            running_mean, running_var,
            weight, bias,
            N, C, HW,
            eps,
            BLOCK=BLOCK,
        )
        return out
