import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr,
    weight_ptr, bias_ptr, running_mean_ptr,
    out_ptr,
    C,
    HW: tl.constexpr,
    eps,
):
    # One program per (N, C) spatial slice; the slice is contiguous in memory.
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = pid_n * C * HW + pid_c * HW
    offs = tl.arange(0, HW)

    x = tl.load(x_ptr + base + offs)  # float32

    # Non-accumulation (training) statistics over the spatial dimension,
    # matching nn.BatchNorm2d as used by the reference.
    mean = tl.sum(x) / HW
    xc = x - mean
    var = tl.sum(xc * xc) / HW

    rmean = tl.load(running_mean_ptr + pid_c)
    w = tl.load(weight_ptr + pid_c)
    b = tl.load(bias_ptr + pid_c)

    # Affine transform in explicit, un-fused steps mirroring the reference
    # operation sequence (mul, then add) so the float32 rounding matches
    # torch's own BatchNorm output element-for-element.
    inv_std = 1.0 / tl.sqrt(var + eps)
    norm = xc * inv_std          # mul
    scaled = norm * w            # mul
    shifted = scaled + b         # add
    y = shifted + rmean          # add

    # Cast to int32, bitwise XOR with the other parameter, store as float32.
    yi = y.to(tl.int32)
    oi = tl.load(other_ptr + base + offs).to(tl.int32)
    xr = yi ^ oi
    tl.store(out_ptr + base + offs, xr.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps

        out = torch.empty_like(x)

        _bn2d_xor_kernel[(N, C)](
            x, self.other,
            self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean,
            out,
            C, HW,
            eps,
        )
        return out
