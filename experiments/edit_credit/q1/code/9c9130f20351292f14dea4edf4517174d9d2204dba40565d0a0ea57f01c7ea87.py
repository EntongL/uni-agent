import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_kernel(
    x_ptr, running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr,
    out_ptr, num_spatial, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    rm = tl.load(running_mean_ptr + c)
    rv = tl.load(running_var_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    inv_std = 1.0 / tl.sqrt(rv + eps)
    total = tl.cdiv(num_spatial, BLOCK)
    for i in range(0, total):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < num_spatial
        x = tl.load(x_ptr + c * num_spatial + offs, mask=mask, other=0.0)
        y = (x - rm) * inv_std * w + b
        tl.store(out_ptr + c * num_spatial + offs, y, mask=mask)


@triton.jit
def _bn2_kernel(
    x_ptr, running_mean_ptr, running_var_ptr, weight_ptr, bias_ptr,
    out_ptr, num_spatial, c1, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    rm = tl.load(running_mean_ptr + c1 + c)
    rv = tl.load(running_var_ptr + c1 + c)
    w = tl.load(weight_ptr + c1 + c)
    b = tl.load(bias_ptr + c1 + c)
    inv_std = 1.0 / tl.sqrt(rv + eps)
    total = tl.cdiv(num_spatial, BLOCK)
    for i in range(0, total):
        offs = i * BLOCK + tl.arange(0, BLOCK)
        mask = offs < num_spatial
        x = tl.load(x_ptr + c * num_spatial + offs, mask=mask, other=0.0)
        y = (x - rm) * inv_std * w + b
        tl.store(out_ptr + (c1 + c) * num_spatial + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        eps = 1e-5
        num_spatial = x1.shape[2] * x1.shape[3]
        out = torch.empty(
            (x1.shape[0], self.num_features1 + self.num_features2,
             x1.shape[2], x1.shape[3]),
            device=x1.device, dtype=x1.dtype,
        )
        BLOCK = 1024
        _bn_kernel[(self.num_features1,)](
            x1, self.bn1.running_mean, self.bn1.running_var,
            self.bn1.weight, self.bn1.bias, out,
            num_spatial, eps, BLOCK=BLOCK,
        )
        _bn2_kernel[(self.num_features2,)](
            x2, self.bn2.running_mean, self.bn2.running_var,
            self.bn2.weight, self.bn2.bias, out,
            num_spatial, self.num_features1, eps, BLOCK=BLOCK,
        )
        return out
