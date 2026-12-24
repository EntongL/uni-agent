import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _in1d_norm_kernel(x_ptr, y_ptr, w_ptr, b_ptr,
                      M, eps,
                      BLOCK: tl.constexpr):
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    x = tl.load(x_ptr + offs * M + n, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / M
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / M
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + n).to(tl.float32)
    b = tl.load(b_ptr + n).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(y_ptr + offs * M + n, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _in1d_stats_kernel(x_ptr, running_mean_ptr, running_var_ptr,
                       M, eps, decay,
                       BLOCK: tl.constexpr):
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    x = tl.load(x_ptr + offs * M + n, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / M
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / M
    rm = tl.load(running_mean_ptr + n).to(tl.float32)
    rv = tl.load(running_var_ptr + n).to(tl.float32)
    new_rm = decay * rm + (1.0 - decay) * mean
    new_rv = decay * rv + (1.0 - decay) * (var + mean * mean)
    tl.store(running_mean_ptr + n, new_rm)
    tl.store(running_var_ptr + n, new_rv)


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
        # x: (C, M)
        C, M = x.shape
        if x.is_contiguous():
            x = x.contiguous()
        y = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(max(1, M))
        _in1d_norm_kernel[(C,)](x, y, self.weight, self.bias,
                                M, self.eps, BLOCK=BLOCK)
        if self.training and self.momentum is not None:
            decay = 1.0 - self.momentum
            _in1d_stats_kernel[(C,)](x, self.running_mean, self.running_var,
                                     M, self.eps, decay, BLOCK=BLOCK)
        return y
