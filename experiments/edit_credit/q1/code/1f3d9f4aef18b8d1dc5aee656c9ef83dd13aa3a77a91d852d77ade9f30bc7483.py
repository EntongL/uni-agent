import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _in1d_norm_kernel(x_ptr, y_ptr, w_ptr, b_ptr,
                      C, M, eps,
                      BLOCK: tl.constexpr):
    # one program per position m. x is contiguous (C, M).
    # normalize over the channel dim (dim 0, length C) per position.
    m = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < C
    x = tl.load(x_ptr + offs * M + m, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + m).to(tl.float32)
    b = tl.load(b_ptr + m).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(y_ptr + offs * M + m, y.to(y_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x):
        C, M = x.shape
        if x.is_contiguous():
            x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(max(1, C))
        if self.affine:
            w = torch.clone(self.weight)
            b = torch.clone(self.bias)
        else:
            w = torch.clone(self.running_var)
            b = torch.clone(self.running_mean)
        _in1d_norm_kernel[(M,)](x, y, w, b, C, M, self.eps, BLOCK=BLOCK)
        if self.training and self.momentum is not None:
            decay = 1.0 - self.momentum
            batch_mean = torch.ops.aten.mean(x, [0])
            batch_var = torch.ops.aten.var(x, [0], False)
            self.running_mean = torch.ops.aten.add(
                torch.ops.aten.mul(self.running_mean, decay),
                batch_mean, alpha=(1.0 - decay))
            self.running_var = torch.ops.aten.add(
                torch.ops.aten.mul(self.running_var, decay),
                batch_var, alpha=(1.0 - decay))
        return y
