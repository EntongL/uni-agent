import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gn_stats_kernel(X, MEAN, RSTD, eps, HW, C, N, K, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    c = pid % C
    n = pid // C
    offs = tl.arange(0, BLOCK_HW)
    base = n * C * HW + c * HW
    m = tl.zeros((BLOCK_HW,), tl.float32)
    s = tl.zeros((BLOCK_HW,), tl.float32)
    for k in range(K):
        blk = base + k * BLOCK_HW + offs
        m += tl.load(X + blk).to(tl.float32)
        s += tl.load(X + blk).to(tl.float32) * tl.load(X + blk).to(tl.float32)
    mean = tl.sum(m, axis=0) / HW
    var = tl.sum(s, axis=0) / HW - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(MEAN + pid, mean)
    tl.store(RSTD + pid, rstd)


@triton.jit
def _gn_norm_kernel(X, MEAN, RSTD, W, B, Y, HW, C, N, K, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_HW)
    for k in range(K):
        h = k * BLOCK_HW + offs
        x = tl.load(X + pid * HW + h).to(tl.float32)
        mean = tl.load(MEAN + pid)
        rstd = tl.load(RSTD + pid)
        c = (pid % C)
        w = tl.load(W + c)
        b = tl.load(B + c)
        y = (x - mean) * rstd * w + b
        tl.store(Y + pid * HW + h, y.to(Y.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, affine=True):
        super().__init__()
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
        x = x.contiguous()
        N, C, H, Wd = x.shape
        HW = H * Wd
        M = N * C
        y = torch.empty_like(x)
        dev = x.device
        mean = torch.empty(M, device=dev, dtype=torch.float32)
        rstd = torch.empty(M, device=dev, dtype=torch.float32)
        if self.affine:
            w = self.weight
            b = self.bias
        else:
            w = x
            b = x
        BLOCK_HW = 1024
        K = triton.cdiv(HW, BLOCK_HW)
        _gn_stats_kernel[(M,)](x, mean, rstd, self.eps, HW, C, N, K, BLOCK_HW=BLOCK_HW)
        _gn_norm_kernel[(M,)](x, mean, rstd, w, b, y, HW, C, N, K, BLOCK_HW=BLOCK_HW)
        return y
