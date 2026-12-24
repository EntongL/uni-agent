import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_train_kernel(
    x_ptr, out_ptr, rm_ptr, rv_ptr, w_ptr, b_ptr,
    HW, n, eps, momentum,
    BLK: tl.constexpr,
):
    # x: (B, C, H, W) contiguous. One program normalizes one (b, c) plane.
    pid = tl.program_id(0)
    c = pid % n
    base = pid * HW
    offs = tl.arange(0, BLK)
    mask = offs < HW
    xb = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)

    mean = tl.sum(xb) / HW
    xc = tl.where(mask, xb - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    y = (xc * rstd) * w + b

    tl.store(out_ptr + base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    # Running stats are updated in-place in train mode (batch statistics).
    old_rm = tl.load(rm_ptr + c).to(tl.float32)
    new_rm = old_rm * (1.0 - momentum) + momentum * mean
    tl.store(rm_ptr + c, new_rm.to(rm_ptr.dtype.element_ty))

    old_rv = tl.load(rv_ptr + c).to(tl.float32)
    new_rv = old_rv * (1.0 - momentum) + momentum * var
    tl.store(rv_ptr + c, new_rv.to(rv_ptr.dtype.element_ty))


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
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty_like(x)
        _instance_norm_train_kernel[(B * C,)](
            x, out, self.running_mean, self.running_var, self.weight, self.bias,
            HW, C, self.eps, self.momentum,
            BLK=triton.next_power_of_2(HW),
        )
        return out
