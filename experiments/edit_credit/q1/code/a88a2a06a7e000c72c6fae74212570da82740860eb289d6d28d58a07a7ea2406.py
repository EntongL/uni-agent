import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_fwd_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    rm_ptr,
    rv_ptr,
    out_ptr,
    HW, eps,
    momentum,
    TRAINING: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW

    base = x_ptr + pid * HW
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    rm = tl.load(rm_ptr + pid).to(tl.float32)
    rv = tl.load(rv_ptr + pid).to(tl.float32)
    inv = 1.0 / tl.sqrt(rv + eps)

    w = tl.load(weight_ptr + pid).to(tl.float32)
    b = tl.load(bias_ptr + pid).to(tl.float32)
    out = (x - rm) * inv * w + b

    tl.store(out_ptr + pid * HW + offs, out, mask=mask)

    if TRAINING:
        mean = tl.sum(x, axis=0) / HW
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / HW
        new_rm = (1.0 - momentum) * rm + momentum * mean
        new_rv = (1.0 - momentum) * rv + momentum * var
        tl.store(rm_ptr + pid, new_rm)
        tl.store(rv_ptr + pid, new_rv)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_features), requires_grad=False)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        B, C, H, W = x.shape
        out = torch.empty_like(x)
        HW = H * W
        BLOCK_SIZE = triton.next_power_of_2(max(1, HW))
        _batchnorm_fwd_kernel[(B * C,)](
            x, self.weight, self.bias, self.running_mean, self.running_var, out,
            HW, self.eps, self.momentum,
            TRAINING=self.training,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
