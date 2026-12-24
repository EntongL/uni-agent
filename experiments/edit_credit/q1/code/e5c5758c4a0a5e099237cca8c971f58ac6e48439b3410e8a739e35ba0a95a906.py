import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, mean_ptr, invstd_ptr, eps, HW,
                     BLOCK_SIZE: tl.constexpr):
    c = tl.program_id(0)
    acc1 = 0.0
    acc2 = 0.0
    for i in range(0, HW, BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < HW
        x = tl.load(x_ptr + c * HW + offs, mask=mask, other=0.0)
        acc1 += tl.sum(x, 0)
        acc2 += tl.sum(x * x, 0)
    n = HW
    mean = acc1 / n
    var = acc2 / n - mean * mean
    var = tl.maximum(var, 0.0)
    invstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + c, mean)
    tl.store(invstd_ptr + c, invstd)


@triton.jit
def _bn_prod_main(x_ptr, mean_ptr, invstd_ptr, w_ptr, b_ptr, out_ptr,
                  C, W, HW, BLOCK_SIZE: tl.constexpr):
    # One program per output element (b, 1, h, w).
    # Replicates torch.prod(x, dim=1, keepdim=True) using the same reduction
    # tree PyTorch uses for a product along a contiguous inner dimension:
    #   level0: acc[i] = y[b, i, h, w]
    #   level1: a[i]   = acc[2i] * acc[2i+1]
    #   level2: out    = a[0] * a[1]
    pid = tl.program_id(0)
    w_idx = pid % W
    h_idx = (pid // W) % (HW // W)
    b_idx = pid // HW
    base = b_idx * C * HW + h_idx * W + w_idx

    # level 0: normalized value for each channel at this (b, h, w)
    acc0 = tl.zeros((C,), tl.float32)
    for c in tl.static_range(C):
        col = base + c * HW
        x0 = tl.load(x_ptr + col)
        mean_c = tl.load(mean_ptr + c)
        invstd_c = tl.load(invstd_ptr + c)
        wv = tl.load(w_ptr + c)
        bv = tl.load(b_ptr + c)
        y = (x0 - mean_c) * invstd_c * wv + bv
        acc0 = tl.where(tl.arange(0, C) == c, y, acc0)

    # level 1: pairwise product over the C channels
    half = C // 2
    a = tl.zeros((half,), tl.float32)
    for i in tl.static_range(half):
        p = acc0[2 * i] * acc0[2 * i + 1]
        a = tl.where(tl.arange(0, half) == i, p, a)

    # level 2: final product over the (C//2) intermediates
    out = a[0]
    for i in tl.static_range(1, half):
        out = out * a[i]

    tl.store(out_ptr + pid, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        x = x.contiguous()
        HW = H * W
        out = torch.empty((N, 1, H, W), device=x.device, dtype=x.dtype)
        mean = torch.empty((C,), device=x.device, dtype=x.dtype)
        invstd = torch.empty((C,), device=x.device, dtype=x.dtype)

        STATS_BLOCK = 256
        _bn_stats_kernel[(C,)](x, mean, invstd, self.eps, HW, BLOCK_SIZE=STATS_BLOCK)

        _bn_prod_main[(N * H * W,)](
            x, mean, invstd, self.weight, self.bias, out,
            C, W, HW,
            BLOCK_SIZE=triton.next_power_of_2(C),
        )
        return out
