import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x1_ptr, x2_ptr, mean_ptr, rstd_ptr,
    N, C1, C2, HW, eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    total = 0.0
    total_sq = 0.0
    numel = N * HW
    offs = tl.arange(0, BLOCK)
    if c < C1:
        C = C1
        x_ptr = x1_ptr
        for n in range(0, N):
            base = n * C * HW + c * HW
            for start in range(0, HW, BLOCK):
                idx = start + offs
                mask = idx < HW
                v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
                total += tl.sum(v)
                total_sq += tl.sum(v * v)
    else:
        c2 = c - C1
        C = C2
        x_ptr = x2_ptr
        for n in range(0, N):
            base = n * C * HW + c2 * HW
            for start in range(0, HW, BLOCK):
                idx = start + offs
                mask = idx < HW
                v = tl.load(x_ptr + base + idx, mask=mask, other=0.0)
                total += tl.sum(v)
                total_sq += tl.sum(v * v)
    mean = total / numel
    var = total_sq / numel - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps)
    tl.store(mean_ptr + c, mean)
    tl.store(rstd_ptr + c, rstd)


@triton.jit
def _bn_apply_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    mean, rstd, w1, b1, w2, b2,
    N, C1, C2, HW,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    if c < C1:
        m = tl.load(mean + c)
        r = tl.load(rstd + c)
        w = tl.load(w1 + c)
        b = tl.load(b1 + c)
        scale = w * r
        shift = b - m * scale
        base = (n * C1 + c) * HW
        for start in range(0, HW, BLOCK):
            idx = start + offs
            mask = idx < HW
            v = tl.load(x1_ptr + base + idx, mask=mask, other=0.0)
            y = v * scale + shift
            tl.store(out_ptr + (n * (C1 + C2) + c) * HW + idx, y, mask=mask)
    else:
        c2 = c - C1
        m = tl.load(mean + c)
        r = tl.load(rstd + c)
        w = tl.load(w2 + c2)
        b = tl.load(b2 + c2)
        scale = w * r
        shift = b - m * scale
        base = (n * C2 + c2) * HW
        for start in range(0, HW, BLOCK):
            idx = start + offs
            mask = idx < HW
            v = tl.load(x2_ptr + base + idx, mask=mask, other=0.0)
            y = v * scale + shift
            tl.store(out_ptr + (n * (C1 + C2) + c) * HW + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('w1', torch.ones(num_features1))
        self.register_buffer('b1', torch.zeros(num_features1))
        self.register_buffer('w2', torch.ones(num_features2))
        self.register_buffer('b2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        dev = x1.device
        mean = torch.empty(C1 + C2, dtype=torch.float32, device=dev)
        rstd = torch.empty(C1 + C2, dtype=torch.float32, device=dev)
        _bn_stats_kernel[(C1 + C2,)](
            x1, x2, mean, rstd, N, C1, C2, HW, self.eps, BLOCK=1024,
        )
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=dev)
        grid = (N, C1 + C2)
        _bn_apply_cat_kernel[grid](
            x1, x2, out,
            mean, rstd, self.w1, self.b1, self.w2, self.b2,
            N, C1, C2, HW,
            BLOCK=1024,
        )
        return out
