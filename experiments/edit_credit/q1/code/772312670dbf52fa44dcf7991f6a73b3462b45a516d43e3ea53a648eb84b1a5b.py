import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _int_xor_kernel(
    y_ptr, other_ptr, out_ptr,
    HW: tl.constexpr,
):
    # One program per (N, C) spatial slice; the slice is contiguous in memory.
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    flat = pid_n * tl.num_programs(1) + pid_c
    base = flat * HW
    offs = tl.arange(0, HW)

    y = tl.load(y_ptr + base + offs)          # float32 affine-normalized BN output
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
        # BatchNorm2d affine-normalized output, computed exactly like the
        # reference (non-accumulation / training mode).  Kept in PyTorch so the
        # floating point result matches the reference bit-for-bit; the bitwise
        # XOR step is integer-exact and only depends on these bits.
        y = F.batch_norm(
            x,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            not self.batch_norm.training,
            self.batch_norm.momentum,
            self.batch_norm.eps,
        )

        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)

        _int_xor_kernel[(N, C)](y, self.other, out, HW)
        return out
