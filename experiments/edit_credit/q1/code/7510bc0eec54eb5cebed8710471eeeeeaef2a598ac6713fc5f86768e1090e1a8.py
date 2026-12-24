import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x1_ptr, x2_ptr,
    mean_ptr, var_ptr,
    N, num_spatial, n1, n2,
    BLOCK_S: tl.constexpr,
):
    # program 0..n1-1 handle x1 channels, n1..n1+n2-1 handle x2 channels
    n = tl.program_id(0)
    if n < n1:
        base = x1_ptr + n * num_spatial
    else:
        base = x2_ptr + (n - n1) * num_spatial
    total = tl.zeros((), dtype=tl.float64)
    total_sq = tl.zeros((), dtype=tl.float64)
    s = tl.arange(0, BLOCK_S)
    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + s
        mask = idx < num_spatial
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float64)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    count = N * num_spatial
    mean = total / count
    var = total_sq / count - mean * mean
    tl.store(mean_ptr + n, mean)
    tl.store(var_ptr + n, var)


@triton.jit
def _bn_apply_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    mean_ptr, var_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    num_spatial, n1, n2,
    eps,
    BLOCK_S: tl.constexpr,
):
    n = tl.program_id(0)
    if n < n1:
        base = x1_ptr + n * num_spatial
        dst = out_ptr + n * num_spatial
        mean = tl.load(mean_ptr + n)
        var = tl.load(var_ptr + n)
        w = tl.load(w1_ptr + n)
        b = tl.load(b1_ptr + n)
    else:
        n2idx = n - n1
        base = x2_ptr + n2idx * num_spatial
        dst = out_ptr + (n1 + n2idx) * num_spatial
        mean = tl.load(mean_ptr + (n1 + n2idx))
        var = tl.load(var_ptr + (n1 + n2idx))
        w = tl.load(w2_ptr + n2idx)
        b = tl.load(b2_ptr + n2idx)
    rstd = tl.rsqrt(var + eps)
    s = tl.arange(0, BLOCK_S)
    for s0 in range(0, num_spatial, BLOCK_S):
        idx = s0 + s
        mask = idx < num_spatial
        x = tl.load(base + idx, mask=mask, other=0.0)
        y = (x - mean) * rstd * w + b
        tl.store(dst + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        n1 = self.num_features1
        n2 = self.num_features2
        H, W = x1.shape[2], x1.shape[3]
        N = x1.shape[0]
        num_spatial = H * W
        dev = x1.device
        eps = 1e-5

        bn1 = self.bn1
        bn2 = self.bn2

        w1 = bn1.weight.to(torch.float64)
        b1 = bn1.bias.to(torch.float64)
        w2 = bn2.weight.to(torch.float64)
        b2 = bn2.bias.to(torch.float64)

        stats = torch.empty(n1 + n2, 2, device=dev, dtype=torch.float64)
        mean_ptr = stats[:, 0]
        var_ptr = stats[:, 1]

        _bn_stats_kernel[(n1 + n2,)](
            x1, x2, mean_ptr, var_ptr,
            N, num_spatial, n1, n2,
            BLOCK_S=1024,
        )

        out = torch.empty(x1.shape[0], n1 + n2, H, W,
                          device=dev, dtype=x1.dtype)

        _bn_apply_cat_kernel[(n1 + n2,)](
            x1, x2, out,
            mean_ptr, var_ptr,
            w1, b1, w2, b2,
            num_spatial, n1, n2,
            eps,
            BLOCK_S=1024,
        )
        return out
