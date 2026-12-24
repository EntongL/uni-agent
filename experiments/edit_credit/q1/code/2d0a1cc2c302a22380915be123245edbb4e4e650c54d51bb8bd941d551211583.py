import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(
    x_ptr,
    mean_ptr,
    var_ptr,
    N,
    HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hw = tl.program_id(1)

    base = pid_c * HW + pid_hw * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    x = x.to(tl.float32)

    s1 = tl.sum(x)
    s2 = tl.sum(x * x)

    tl.atomic_add(mean_ptr + pid_c, s1)
    tl.atomic_add(var_ptr + pid_c, s2)


@triton.jit
def _bn2d_apply_kernel(
    x_ptr,
    mean_ptr,
    var_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    eps,
    alpha,
    N,
    HW,
    BLOCK_SIZE: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hw = tl.program_id(1)

    base = pid_c * HW + pid_hw * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = tl.arange(0, BLOCK_SIZE) < BLOCK_SIZE

    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)

    mean = tl.load(mean_ptr + pid_c)
    var = tl.load(var_ptr + pid_c)
    w = tl.load(weight_ptr + pid_c).to(tl.float32)
    b = tl.load(bias_ptr + pid_c).to(tl.float32)

    inv_std = 1.0 / tl.sqrt(var + eps)
    y = (x - mean) * inv_std * w + b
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

        mean_acc = torch.zeros(C, device=x.device, dtype=torch.float32)
        var_acc = torch.zeros(C, device=x.device, dtype=torch.float32)

        _bn2d_stats_kernel[grid](x, mean_acc, var_acc, N, HW, BLOCK_SIZE=BLOCK_SIZE)

        count = N * HW
        mean = mean_acc / count
        var = var_acc / count - mean * mean

        _bn2d_apply_kernel[grid](
            x,
            mean,
            var,
            self.batchnorm.weight,
            self.batchnorm.bias,
            out,
            self.eps,
            self.alpha,
            N,
            HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
