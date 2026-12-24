import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_train_cat(
    x1_ptr, x2_ptr, out_ptr,
    w1_ptr, b1_ptr, rm1_ptr, rv1_ptr,
    w2_ptr, b2_ptr, rm2_ptr, rv2_ptr,
    N, C1, C2, HW, eps, momentum,
    BLOCK_HW: tl.constexpr,
):
    c = tl.program_id(0)
    hw_start = tl.program_id(1) * BLOCK_HW
    hw_offs = hw_start + tl.arange(0, BLOCK_HW)
    mask = hw_offs < HW
    total_c = C1 + C2
    nHW = N * HW
    denom = nHW - 1
    if c < C1:
        x_base = x1_ptr + c * HW
        out_base = out_ptr + c * HW
        w = tl.load(w1_ptr + c)
        b = tl.load(b1_ptr + c)
        sum_x = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        sum_x2 = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        for n in range(0, N):
            x = tl.load(x_base + n * C1 * HW + hw_offs, mask=mask, other=0.0)
            xm = tl.where(mask, x, 0.0)
            sum_x += xm
            sum_x2 += xm * xm
        mean = tl.sum(sum_x) / nHW
        var = tl.sum(sum_x2) / nHW - mean * mean
        var = var * nHW / denom
        inv_std = tl.math.rsqrt(var + eps)
        for n in range(0, N):
            x = tl.load(x_base + n * C1 * HW + hw_offs, mask=mask, other=0.0)
            y = (x - mean) * inv_std * w + b
            tl.store(out_base + n * total_c * HW + hw_offs, y, mask=mask)
        rm_old = tl.load(rm1_ptr + c)
        rv_old = tl.load(rv1_ptr + c)
        tl.store(rm1_ptr + c, (1.0 - momentum) * rm_old + momentum * mean)
        tl.store(rv1_ptr + c, (1.0 - momentum) * rv_old + momentum * var)
    else:
        c2 = c - C1
        x_base = x2_ptr + c2 * HW
        out_base = out_ptr + c * HW
        w = tl.load(w2_ptr + c2)
        b = tl.load(b2_ptr + c2)
        sum_x = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        sum_x2 = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        for n in range(0, N):
            x = tl.load(x_base + n * C2 * HW + hw_offs, mask=mask, other=0.0)
            xm = tl.where(mask, x, 0.0)
            sum_x += xm
            sum_x2 += xm * xm
        mean = tl.sum(sum_x) / nHW
        var = tl.sum(sum_x2) / nHW - mean * mean
        var = var * nHW / denom
        inv_std = tl.math.rsqrt(var + eps)
        for n in range(0, N):
            x = tl.load(x_base + n * C2 * HW + hw_offs, mask=mask, other=0.0)
            y = (x - mean) * inv_std * w + b
            tl.store(out_base + n * total_c * HW + hw_offs, y, mask=mask)
        rm_old = tl.load(rm2_ptr + c2)
        rv_old = tl.load(rv2_ptr + c2)
        tl.store(rm2_ptr + c2, (1.0 - momentum) * rm_old + momentum * mean)
        tl.store(rv2_ptr + c2, (1.0 - momentum) * rv_old + momentum * var)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.eps = 1e-5
        self.momentum = 0.1

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        BLOCK_HW = 256
        grid = (C1 + C2, triton.cdiv(HW, BLOCK_HW))
        _bn_train_cat[grid](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias, self.bn1.running_mean, self.bn1.running_var,
            self.bn2.weight, self.bn2.bias, self.bn2.running_mean, self.bn2.running_var,
            N, C1, C2, HW, self.eps, self.momentum,
            BLOCK_HW=BLOCK_HW,
        )
        return out
