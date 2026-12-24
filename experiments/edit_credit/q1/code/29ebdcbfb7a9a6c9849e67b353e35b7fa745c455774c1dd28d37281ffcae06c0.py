import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr, mean_ptr, var_ptr, C, NW, BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = x_ptr + c * NW
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, NW, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < NW
        v = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        s += v
        sq += v * v
    mean = tl.sum(s) / NW
    var = tl.sum(sq) / NW - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    w1_ptr, b1_ptr, m1_ptr, v1_ptr,
    w2_ptr, b2_ptr, m2_ptr, v2_ptr,
    C1, C2, HW, N,
    eps,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total_c = C1 + C2
    hw_tiles = tl.cdiv(HW, BLOCK_HW)
    total = N * total_c * hw_tiles
    for t in range(pid, total, num):
        hw_tile = t % hw_tiles
        rest = t // hw_tiles
        c = rest % total_c
        n = rest // total_c
        hw_offs = hw_tile * BLOCK_HW + tl.arange(0, BLOCK_HW)
        mask = hw_offs < HW
        if c < C1:
            x = tl.load(x1_ptr + n * C1 * HW + c * HW + hw_offs, mask=mask, other=0.0).to(tl.float32)
            mean = tl.load(m1_ptr + c).to(tl.float32)
            var = tl.load(v1_ptr + c).to(tl.float32)
            w = tl.load(w1_ptr + c).to(tl.float32)
            b = tl.load(b1_ptr + c).to(tl.float32)
        else:
            c2 = c - C1
            x = tl.load(x2_ptr + n * C2 * HW + c2 * HW + hw_offs, mask=mask, other=0.0).to(tl.float32)
            mean = tl.load(m2_ptr + c2).to(tl.float32)
            var = tl.load(v2_ptr + c2).to(tl.float32)
            w = tl.load(w2_ptr + c2).to(tl.float32)
            b = tl.load(b2_ptr + c2).to(tl.float32)
        inv_std = tl.math.rsqrt(var + eps)
        y = (x - mean) * inv_std * w + b
        tl.store(out_ptr + n * total_c * HW + c * HW + hw_offs, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.eps = 1e-5

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        NW = N * HW
        dev = x1.device
        mean1 = torch.empty(C1, device=dev, dtype=torch.float32)
        var1 = torch.empty(C1, device=dev, dtype=torch.float32)
        mean2 = torch.empty(C2, device=dev, dtype=torch.float32)
        var2 = torch.empty(C2, device=dev, dtype=torch.float32)
        _bn_stats_kernel[(C1,)](x1, mean1, var1, C1, NW, BLOCK=1024)
        _bn_stats_kernel[(C2,)](x2, mean2, var2, C2, NW, BLOCK=1024)
        out = torch.empty((N, C1 + C2, H, W), device=dev, dtype=x1.dtype)
        BLOCK_HW = 128
        _bn_cat_kernel[(256,)](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias, mean1, var1,
            self.bn2.weight, self.bn2.bias, mean2, var2,
            C1, C2, HW, N, self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
