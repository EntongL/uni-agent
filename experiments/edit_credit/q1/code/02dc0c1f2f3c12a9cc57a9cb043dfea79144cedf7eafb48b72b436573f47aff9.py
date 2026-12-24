import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    C1, C2, HW, N,
    eps,
    BLOCK: tl.constexpr,
):
    total_c = C1 + C2
    nw = N * HW
    # Batch statistics per channel (reduction over N*HW).
    for c in range(0, C1):
        base = x1_ptr + c * HW
        s = tl.zeros((BLOCK,), dtype=tl.float32)
        sq = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, nw, BLOCK):
            offs = off + tl.arange(0, BLOCK)
            m = offs < nw
            v = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
            s += v
            sq += v * v
        mean1 = tl.sum(s) / nw
        var1 = tl.sum(sq) / nw - mean1 * mean1
        inv1 = tl.math.rsqrt(var1 + eps)
        w = tl.load(w1_ptr + c).to(tl.float32)
        b = tl.load(b1_ptr + c).to(tl.float32)
        for n in range(0, N):
            for hw0 in range(0, HW, BLOCK):
                offs = hw0 + tl.arange(0, BLOCK)
                m = offs < HW
                x = tl.load(x1_ptr + n * C1 * HW + c * HW + offs, mask=m, other=0.0).to(tl.float32)
                y = (x - mean1) * inv1 * w + b
                tl.store(out_ptr + n * total_c * HW + c * HW + offs, y.to(out_ptr.dtype.element_ty), mask=m)
    for c2 in range(0, C2):
        base = x2_ptr + c2 * HW
        s = tl.zeros((BLOCK,), dtype=tl.float32)
        sq = tl.zeros((BLOCK,), dtype=tl.float32)
        for off in range(0, nw, BLOCK):
            offs = off + tl.arange(0, BLOCK)
            m = offs < nw
            v = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
            s += v
            sq += v * v
        mean2 = tl.sum(s) / nw
        var2 = tl.sum(sq) / nw - mean2 * mean2
        inv2 = tl.math.rsqrt(var2 + eps)
        w = tl.load(w2_ptr + c2).to(tl.float32)
        b = tl.load(b2_ptr + c2).to(tl.float32)
        for n in range(0, N):
            for hw0 in range(0, HW, BLOCK):
                offs = hw0 + tl.arange(0, BLOCK)
                m = offs < HW
                x = tl.load(x2_ptr + n * C2 * HW + c2 * HW + offs, mask=m, other=0.0).to(tl.float32)
                y = (x - mean2) * inv2 * w + b
                tl.store(out_ptr + n * total_c * HW + (C1 + c2) * HW + offs, y.to(out_ptr.dtype.element_ty), mask=m)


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
        dev = x1.device
        out = torch.empty((N, C1 + C2, H, W), device=dev, dtype=x1.dtype)
        _bn_cat_kernel[(1,)](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            C1, C2, HW, N, self.eps,
            BLOCK=1024,
        )
        return out
