import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_affine_kernel(
    x_ptr,
    weight_ptr, bias_ptr, running_mean_ptr,
    y_ptr,
    C,
    HW: tl.constexpr,
    eps,
):
    # One program per (N, C) spatial slice; the slice is contiguous in memory.
    # Compute the BatchNorm2d affine transform y = w * (x - mean) / std + b +
    # rmean, reproducing nn.BatchNorm2d in its non-accumulation (training)
    # mode over the spatial dimension.  This keeps the normalization work in
    # Triton; the final float->int cast is delegated to torch so it is
    # bitwise-identical to the reference's x.int().
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    base = pid_n * C * HW + pid_c * HW
    offs = tl.arange(0, HW)

    x = tl.load(x_ptr + base + offs)  # float32

    mean = tl.sum(x) / HW
    xc = x - mean
    var = tl.sum(xc * xc) / HW

    rmean = tl.load(running_mean_ptr + pid_c)
    w = tl.load(weight_ptr + pid_c)
    b = tl.load(bias_ptr + pid_c)

    scale = w / tl.sqrt(var + eps)
    y = tl.fma(xc, scale, b + rmean)  # float32

    tl.store(y_ptr + base + offs, y)


@triton.jit
def _xor_store_kernel(
    a_ptr, b_ptr, out_ptr, total,
    BLOCK: tl.constexpr,
):
    # Elementwise int32 XOR of two equal-shaped tensors, stored as float32.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    r = (a ^ b).to(tl.float32)
    tl.store(out_ptr + offs, r, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        eps = self.batch_norm.eps

        y = torch.empty_like(x)
        _bn2d_affine_kernel[(N, C)](
            x,
            self.batch_norm.weight, self.batch_norm.bias,
            self.batch_norm.running_mean,
            y,
            C, HW,
            eps,
        )

        # torch's float32 -> int32 conversion matches the reference bitwise,
        # independent of the Triton/NPU cast rounding mode.
        a = y.int()
        b = self.other.int()

        out = torch.empty_like(x)
        total = x.numel()
        BLOCK = 1024
        _xor_store_kernel[(triton.cdiv(total, BLOCK),)](a, b, out, total, BLOCK)
        return out
