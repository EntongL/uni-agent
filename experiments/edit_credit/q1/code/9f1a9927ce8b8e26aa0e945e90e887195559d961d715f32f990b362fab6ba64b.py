import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm_stats_kernel(X, Sums, SumSq, F, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // F
    c = pid % F
    base = (n * F + c) * H * W
    total = H * W
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    ss = tl.zeros((BLOCK,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(X + base + offs, mask=mask, other=0.0).to(tl.float32)
    s += x
    ss += x * x
    tl.store(Sums + pid, tl.sum(s, axis=0))
    tl.store(SumSq + pid, tl.sum(ss, axis=0))


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        eps = 1e-5
        n1, f1, h, w = x1.shape
        n2, f2, h2, w2 = x2.shape
        total = h * w
        dtype = x1.dtype
        dev = x1.device
        BLOCK = 1024
        s1 = torch.empty((n1 * f1,), device=dev, dtype=torch.float32)
        q1 = torch.empty((n1 * f1,), device=dev, dtype=torch.float32)
        s2 = torch.empty((n2 * f2,), device=dev, dtype=torch.float32)
        q2 = torch.empty((n2 * f2,), device=dev, dtype=torch.float32)
        _batchnorm_stats_kernel[(n1 * f1,)](x1, s1, q1, f1, h, w, BLOCK=BLOCK)
        _batchnorm_stats_kernel[(n2 * f2,)](x2, s2, q2, f2, h2, w2, BLOCK=BLOCK)
        t = torch.tensor(float(total), device=dev, dtype=torch.float32)
        m1 = s1 / t
        v1 = torch.clamp_min(q1 / t - m1 * m1, 0.0)
        m2 = s2 / t
        v2 = torch.clamp_min(q2 / t - m2 * m2, 0.0)
        y1 = (x1 - m1.view(n1, f1, 1, 1)) * torch.rsqrt(v1 + eps).view(n1, f1, 1, 1)
        y2 = (x2 - m2.view(n2, f2, 1, 1)) * torch.rsqrt(v2 + eps).view(n2, f2, 1, 1)
        return torch.cat([y1, y2], dim=1).to(dtype)
