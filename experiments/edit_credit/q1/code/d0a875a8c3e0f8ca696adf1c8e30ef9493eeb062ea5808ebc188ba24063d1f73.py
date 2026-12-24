import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_meanvar_kernel(
    x_ptr,
    mean_ptr,
    var_ptr,
    H,
    W,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per channel. x is contiguous (N, C, H, W).
    c = tl.program_id(0)
    base = x_ptr + c * H * W
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < H * W
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float64)
    s = tl.sum(x)
    ss = tl.sum(x * x)
    n = H * W
    mean = s / n
    var = ss / n - mean * mean
    tl.store(mean_ptr + c, mean.to(tl.float32))
    tl.store(var_ptr + c, var.to(tl.float32))


@triton.jit
def _bn2d_apply_kernel(
    x_ptr,
    out_ptr,
    mean_ptr,
    var_ptr,
    weight_ptr,
    bias_ptr,
    eps,
    alpha,
    C,
    numel,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    c = (offs // (numel // C)).to(tl.int32)
    mean = tl.load(mean_ptr + c, mask=mask)
    var = tl.load(var_ptr + c, mask=mask)
    w = tl.load(weight_ptr + c, mask=mask)
    b = tl.load(bias_ptr + c, mask=mask)
    x = tl.load(x_ptr + offs, mask=mask)
    y = (x - mean) * tl.rsqrt(var + eps) * w + b
    y = tl.minimum(tl.maximum(y, -alpha), alpha)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, alpha):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        N, C, H, W = x.shape
        numel = x.numel()
        mean = torch.empty(C, device=x.device, dtype=torch.float32)
        var = torch.empty(C, device=x.device, dtype=torch.float32)
        _bn2d_meanvar_kernel[(C,)](
            x, mean, var, H, W, self.eps, BLOCK_SIZE=1024
        )
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _bn2d_apply_kernel[grid](
            x, out, mean, var,
            self.batchnorm.weight, self.batchnorm.bias,
            self.eps, self.alpha, C, numel,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
