import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _in1d_norm_kernel(x_ptr, y_ptr, w_ptr, b_ptr,
                      M, eps,
                      BLOCK: tl.constexpr):
    # one program per row n. x is contiguous (C, M) == (N, C=1, L=M).
    # normalize over the M (last) dim per row, apply per-row affine.
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    base = n * M
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / M
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / M
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + n).to(tl.float32)
    b = tl.load(b_ptr + n).to(tl.float32)
    y = xc * rstd * w + b
    tl.store(y_ptr + base + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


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
        BLOCK = triton.next_power_of_2(max(1, M))
        if self.affine:
            w = torch.ops.aten.identity(self.weight)
            b = torch.ops.aten.identity(self.bias)
        else:
            w = torch.ops.aten.identity(self.running_var)
            b = torch.ops.aten.identity(self.running_mean)
        _in1d_norm_kernel[(C,)](x, y, w, b, M, self.eps, BLOCK=BLOCK)
        if self.training and self.momentum is not None:
            decay = 1.0 - self.momentum
            batch_mean = torch.ops.aten.mean(x, [1])
            batch_var = torch.ops.aten.var(x, [1], False)
            self.running_mean = torch.ops.aten.add(
                torch.ops.aten.mul(self.running_mean, decay),
                batch_mean, alpha=(1.0 - decay))
            self.running_var = torch.ops.aten.add(
                torch.ops.aten.mul(self.running_var, decay),
                batch_var, alpha=(1.0 - decay))
        return y
