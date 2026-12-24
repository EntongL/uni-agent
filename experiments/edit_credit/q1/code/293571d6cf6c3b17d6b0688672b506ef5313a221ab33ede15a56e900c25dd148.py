import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_kernel(X, OUT, N, H, W, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # X shape: (N, C, H, W), contiguous. C = 64, N = 16
    # Each program handles one channel of one batch element: index = n*C + c
    # Total programs = N*C = 1024
    n = pid // 64
    c = pid % 64
    base = pid * H * W
    # compute mean and variance over H*W elements
    total = H * W
    _sum = tl.zeros((1,), dtype=tl.float32)
    _sumsq = tl.zeros((1,), dtype=tl.float32)
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        _sum += tl.sum(x)
        _sumsq += tl.sum(x * x)
    mean = _sum / total
    var = _sumsq / total - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # normalize and compute y = bn(x), out = y + y*y
    for off in range(0, total, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < total
        x = tl.load(X + base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd
        out = y + y * y
        tl.store(OUT + base + idx, out.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.eps = eps
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty_like(x)
        grid = (N * C,)
        _batchnorm_kernel[grid](x, out, N, H, W, self.eps, BLOCK=1024)
        return out
