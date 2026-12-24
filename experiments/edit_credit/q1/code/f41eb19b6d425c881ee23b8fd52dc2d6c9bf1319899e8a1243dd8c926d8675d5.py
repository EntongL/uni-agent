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
    C, H, W,
    eps,
    alpha,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W
    c = pid // HW
    hw = pid % HW

    base = c * HW + hw
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    x = tl.load(x_ptr + base + offs * HW, mask=mask)
    rm = tl.load(running_mean_ptr + offs, mask=mask)
    rv = tl.load(running_var_ptr + offs, mask=mask)
    w = tl.load(weight_ptr + offs, mask=mask)
    b = tl.load(bias_ptr + offs, mask=mask)

    inv_std = 1.0 / tl.sqrt(rv + eps)
    y = (x - rm) * inv_std * w + b
    y = tl.minimum(tl.maximum(y, -alpha), alpha)

    tl.store(out_ptr + base + offs * HW, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        _bn2d_hardtanh_kernel[(C,)](
            x,
            self.batchnorm.running_mean,
            self.batchnorm.running_var,
            self.batchnorm.weight,
            self.batchnorm.bias,
            out,
            C, H, W,
            self.eps,
            self.alpha,
            BLOCK_SIZE=triton.next_power_of_2(C),
        )
        return out
