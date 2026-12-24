import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    w1_ptr, b1_ptr, w2_ptr, b2_ptr,
    n1, n2, B, H, W, eps,
    BLOCK: tl.constexpr,
):
    total1 = B * n1
    total = B * (n1 + n2)
    HW = H * W
    nprog = tl.num_programs(0)
    prog = tl.program_id(0)
    for plane in range(prog, total, nprog):
        if plane < total1:
            b = plane // n1
            c = plane % n1
            base = x1_ptr + (b * n1 + c) * HW
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for i in tl.range(0, HW, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                mask = offs < HW
                v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                acc += v
            mean = tl.sum(acc) / HW
            acc2 = tl.zeros([BLOCK], dtype=tl.float32)
            for i in tl.range(0, HW, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                mask = offs < HW
                v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                d = v - mean
                acc2 += d * d
            var = tl.sum(acc2) / HW
            rstd = tl.math.rsqrt(var + eps)
            wt = tl.load(w1_ptr + c)
            bs = tl.load(b1_ptr + c)
            for i in tl.range(0, HW, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                mask = offs < HW
                v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                y = (v - mean) * rstd * wt + bs
                tl.store(out_ptr + (b * (n1 + n2) + c) * HW + offs, y, mask=mask)
        else:
            p2 = plane - total1
            b = p2 // n2
            c = p2 % n2
            base = x2_ptr + (b * n2 + c) * HW
            acc = tl.zeros([BLOCK], dtype=tl.float32)
            for i in tl.range(0, HW, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                mask = offs < HW
                v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                acc += v
            mean = tl.sum(acc) / HW
            acc2 = tl.zeros([BLOCK], dtype=tl.float32)
            for i in tl.range(0, HW, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                mask = offs < HW
                v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                d = v - mean
                acc2 += d * d
            var = tl.sum(acc2) / HW
            rstd = tl.math.rsqrt(var + eps)
            wt = tl.load(w2_ptr + c)
            bs = tl.load(b2_ptr + c)
            for i in tl.range(0, HW, BLOCK):
                offs = i + tl.arange(0, BLOCK)
                mask = offs < HW
                v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
                y = (v - mean) * rstd * wt + bs
                tl.store(out_ptr + (b * (n1 + n2) + (n1 + c)) * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        B, n1, H, W = x1.shape
        n2 = x2.shape[1]
        out = torch.empty((B, n1 + n2, H, W), device=x1.device, dtype=x1.dtype)
        eps = self.bn1.eps
        grid = (256,)
        _bn_cat_kernel[grid](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            n1, n2, B, H, W, eps,
            BLOCK=1024,
        )
        return out
