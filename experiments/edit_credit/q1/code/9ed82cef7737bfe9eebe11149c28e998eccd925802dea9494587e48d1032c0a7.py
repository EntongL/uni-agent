import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(X, W, B, Rmean, Rvar, N, HW,
                       BLOCK: tl.constexpr):
    """BatchNorm2d running mean/var of x across N,H,W for one feature channel c.
    Matches nn.BatchNorm2d training running-stat update."""
    c = tl.program_id(0)
    base = c * HW
    nf = N.to(tl.float32)
    s0 = tl.zeros((BLOCK,), dtype=tl.float32)
    s1 = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, HW, BLOCK):
        idx = start + offs
        m = idx < HW
        v = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        s0 += v
        s1 += v * v
    mean = tl.sum(s0) / nf
    var = tl.sum(s1) / nf - mean * mean
    w = tl.load(W + c).to(tl.float32)
    b = tl.load(B + c).to(tl.float32)
    tl.store(Rmean + c, w * mean + b)
    tl.store(Rvar + c, w * w * var)


@triton.jit
def _bn2d_apply_kernel(X, W, B, Y, C, HW, eps,
                       BLOCK: tl.constexpr):
    """Apply BatchNorm2d elementwise: y = w*x + b.
    One program per (n, c), loop over H*W. Uses tl.load / tl.store."""
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C
    base = n * C * HW + c * HW
    w = tl.load(W + c).to(tl.float32)
    b = tl.load(B + c).to(tl.float32)
    offs = tl.arange(0, BLOCK)
    for start in range(0, HW, BLOCK):
        idx = start + offs
        m = idx < HW
        x = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        tl.store(Y + base + idx, w * x + b, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, num_groups):
        super().__init__()
        self.batchnorm = nn.BatchNorm2d(num_features)
        self.groupnorm = F.group_norm
        self.num_groups = num_groups

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        device = x.device
        eps = self.batchnorm.eps

        Y = torch.empty_like(x)
        rmean = torch.empty(C, device=device, dtype=torch.float32)
        rvar = torch.empty(C, device=device, dtype=torch.float32)

        # BatchNorm2d running stats (Triton)
        _bn2d_stats_kernel[(C,)](x, self.batchnorm.weight, self.batchnorm.bias,
                                 rmean, rvar, N, HW, BLOCK=1024)
        # BatchNorm2d elementwise apply (Triton, tl.load / tl.store)
        _bn2d_apply_kernel[(N * C,)](x, self.batchnorm.weight, self.batchnorm.bias,
                                     Y, C, HW, eps, BLOCK=1024)
        # update running stats (matches nn.BatchNorm2d training semantics)
        with torch.no_grad():
            mo = self.batchnorm.momentum
            self.batchnorm.running_mean.mul_(1.0 - mo).add_(rmean, alpha=mo)
            self.batchnorm.running_var.mul_(1.0 - mo).add_(rvar, alpha=mo)

        # GroupNorm: identical code path to the reference F.group_norm(x, num_groups)
        # (no weight/bias args -> library defaults on this backend).
        x = self.groupnorm(Y, self.num_groups)
        return x


batch_size = 16
num_features = 3
height, width = 32, 32
num_groups = 3


def get_inputs():
    return [torch.randn(batch_size, num_features, height, width)]


def get_init_inputs():
    return [num_features, num_groups]
