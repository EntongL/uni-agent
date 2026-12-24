import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    rm_ptr,
    rv_ptr,
    out_ptr,
    H, W, eps,
    training,
    momentum,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    hw = H * W
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < hw

    base = x_ptr + pid * hw
    x = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)

    # normalize over spatial dims (H*W)
    mean = tl.sum(x, axis=0) / hw
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / hw
    inv = 1.0 / tl.sqrt(var + eps)

    w = tl.load(weight_ptr + pid).to(tl.float32)
    b = tl.load(bias_ptr + pid).to(tl.float32)
    out = (xc * inv) * w + b

    tl.store(out_ptr + pid * hw + offs, out, mask=mask)

    if training:
        rm = tl.load(rm_ptr + pid)
        rv = tl.load(rv_ptr + pid)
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
        hw = H * W
        BLOCK_SIZE = triton.next_power_of_2(max(1, hw))
        _instance_norm_kernel[(B * C,)](
            x, self.weight, self.bias, self.running_mean, self.running_var, out,
            H, W, self.eps, self.training, self.momentum,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
