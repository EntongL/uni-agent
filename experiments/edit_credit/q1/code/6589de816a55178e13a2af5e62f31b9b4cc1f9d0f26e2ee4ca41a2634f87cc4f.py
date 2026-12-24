import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_hardtanh_kernel(
    x_ptr,
    running_mean_ptr,
    running_var_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    eps,
    alpha,
    HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hw = tl.program_id(1)

    base = pid_c * HW + pid_hw * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE

    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)

    rm = tl.load(running_mean_ptr + pid_c).to(tl.float32)
    rv = tl.load(running_var_ptr + pid_c).to(tl.float32)
    w = tl.load(weight_ptr + pid_c).to(tl.float32)
    b = tl.load(bias_ptr + pid_c).to(tl.float32)

    inv_std = 1.0 / tl.sqrt(rv + eps)
    y = (x - rm) * inv_std * w + b
    y = tl.maximum(tl.minimum(y, alpha), -alpha)

    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha
        self.eps = eps
        self.num_features = num_features

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        x = x.contiguous()
        out = torch.empty_like(x)

        BLOCK_SIZE = 1024
        grid = (C, triton.cdiv(HW, BLOCK_SIZE))

        _bn2d_hardtanh_kernel[grid](
            x,
            self.batchnorm.running_mean,
            self.batchnorm.running_var,
            self.batchnorm.weight,
            self.batchnorm.bias,
            out,
            self.eps,
            self.alpha,
            HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
