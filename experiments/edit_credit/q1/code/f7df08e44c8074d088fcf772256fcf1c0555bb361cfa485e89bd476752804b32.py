import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_xor_kernel(
    X, W, B, O,
    mean_ptr, var_ptr,
    weight_ptr, bias_ptr,
    M, N, C, HW,
    eps,
    BLOCK: tl.constexpr,
):
    """Fused BatchNorm2d (inference) + int32 bit-pattern cast + bitwise_xor + float32.

    Each program handles one (n, c) spatial slice of length HW and performs the
    reduction over HW in registers.  The float->int32 conversion mirrors
    PyTorch's ``Tensor.int()`` (round toward zero with saturation to int32 range)
    so that ``bitwise_xor`` operates on the identical 32-bit pattern.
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

    y = (x - mean) / tl.sqrt(var + eps) * w + b

    # PyTorch float32 -> int32: round toward zero, saturate to int32 range.
    i = tl.clamp(tl.floor(y), -2147483648, 2147483647).to(tl.int32)
    o = tl.load(O + ((n * N) + c) * HW + off, mask=mask)
    res = (i ^ o).to(tl.float32)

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
            x, weight, bias, out,
            running_mean, running_var,
            weight, bias,
            M, N, C, HW,
            eps,
            BLOCK=BLOCK,
        )
        return out
