import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _groupnorm_kernel(X, Y, G, B, HW, N, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * HW
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    ptr = X + base + offs
    vals = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
    s = tl.sum(vals, 0)
    sq = tl.sum(vals * vals, 0)
    mean = s / HW
    var = sq / HW - mean * mean
    std = tl.sqrt(var + eps)
    rstd = 1.0 / std
    m = tl.load(G + pid)
    b = tl.load(B + pid)
    y = (vals - mean) * rstd
    y = y.to(X.dtype.element_ty)
    y = y.to(tl.float32) * m + b
    tl.store(Y + base + offs, y.to(Y.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x):
        if not self.affine:
            return x
        x = x.contiguous()
        nd = x.dim()
        N = x.shape[0]
        C = x.shape[1]
        hw = int(x.numel() // (N * C))
        out = torch.empty_like(x)
        eps = self.eps
        g = self.weight
        b = self.bias
        _groupnorm_kernel[(N * C,)](
            x, out, g, b, hw, N, eps,
            BLOCK=triton.next_power_of_2(hw),
        )
        return out
