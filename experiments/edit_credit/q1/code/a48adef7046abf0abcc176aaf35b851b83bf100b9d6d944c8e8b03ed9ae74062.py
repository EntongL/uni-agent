import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _in1d_norm_kernel(x_ptr, y_ptr, w_ptr, b_ptr,
                      M, eps,
                      HAS_AFFINE: tl.constexpr,
                      BLOCK: tl.constexpr):
    # one program per channel row n. x is contiguous (C, M) == (N, C=1, L=M).
    # InstanceNorm1d with N=1 reduces to a per-channel LayerNorm over M.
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
    if HAS_AFFINE:
        y = xc * rstd * w + b
    else:
        y = xc * rstd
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
        if not x.is_contiguous():
            x = x.contiguous()
        y = torch.empty_like(x)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = self.running_var
            b = self.running_mean
        # Fixed, compile-time BLOCK via a constexpr branch (no runtime tl.constexpr).
        if M <= 128:
            BLOCK = 128
        elif M <= 256:
            BLOCK = 256
        elif M <= 512:
            BLOCK = 512
        elif M <= 1024:
            BLOCK = 1024
        elif M <= 2048:
            BLOCK = 2048
        else:
            BLOCK = 4096
        _in1d_norm_kernel[(C,)](x, y, w, b, M, self.eps,
                                HAS_AFFINE=self.affine, BLOCK=BLOCK)
        return y
