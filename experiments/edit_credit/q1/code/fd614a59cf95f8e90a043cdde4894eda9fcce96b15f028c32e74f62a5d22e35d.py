import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, Sum, SumSq, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    total = H * W
    x = tl.load(X + ((n * C + c) * H * W) + tl.arange(0, BLOCK),
                mask=tl.arange(0, BLOCK) < total, other=0.0).to(tl.float32)
    tl.store(Sum + pid, tl.sum(x, axis=0))
    tl.store(SumSq + pid, tl.sum(x * x, axis=0))


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        n, c1, h, w = x1.shape
        c2 = self.num_features2
        total = h * w
        dev = x1.device
        dtype = x1.dtype
        eps = 1e-5
        BLOCK = 1024
        s1 = torch.empty((n * c1,), device=dev, dtype=torch.float32)
        q1 = torch.empty((n * c1,), device=dev, dtype=torch.float32)
        s2 = torch.empty((n * c2,), device=dev, dtype=torch.float32)
        q2 = torch.empty((n * c2,), device=dev, dtype=torch.float32)
        _bn_stats_kernel[(n * c1,)](x1, s1, q1, c1, h, w, BLOCK=BLOCK)
        _bn_stats_kernel[(n * c2,)](x2, s2, q2, c2, h, w, BLOCK=BLOCK)
        t = torch.tensor(float(total), device=dev, dtype=torch.float32)
        w1 = self.bn1.weight.to(torch.float32)
        b1 = self.bn1.bias.to(torch.float32)
        w2 = self.bn2.weight.to(torch.float32)
        b2 = self.bn2.bias.to(torch.float32)
        m1 = s1 / t
        v1 = torch.clamp_min(q1 / t - m1 * m1, 0.0)
        g1 = torch.rsqrt(v1 + eps)
        m2 = s2 / t
        v2 = torch.clamp_min(q2 / t - m2 * m2, 0.0)
        g2 = torch.rsqrt(v2 + eps)
        y1 = (x1 - m1.view(n, c1, 1, 1)) * g1.view(n, c1, 1, 1) * w1.view(1, c1, 1, 1) + b1.view(1, c1, 1, 1)
        y2 = (x2 - m2.view(n, c2, 1, 1)) * g2.view(n, c2, 1, 1) * w2.view(1, c2, 1, 1) + b2.view(1, c2, 1, 1)
        return torch.cat([y1, y2], dim=1).to(dtype)
