import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_apply_cat(
    x1_ptr, x2_ptr, out_ptr,
    w1_ptr, b1_ptr, mean1_ptr, var1_ptr,
    w2_ptr, b2_ptr, mean2_ptr, var2_ptr,
    N, C1, C2, HW, eps,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    hw_block = tl.program_id(1)
    n = pid // (C1 + C2)
    c = pid % (C1 + C2)
    hw_start = hw_block * BLOCK_HW
    hw_offs = hw_start + tl.arange(0, BLOCK_HW)
    mask = hw_offs < HW
    total_c = C1 + C2
    if c < C1:
        x = tl.load(x1_ptr + n * C1 * HW + c * HW + hw_offs, mask=mask, other=0.0)
        mean = tl.load(mean1_ptr + c)
        var = tl.load(var1_ptr + c)
        w = tl.load(w1_ptr + c)
        b = tl.load(b1_ptr + c)
    else:
        c2 = c - C1
        x = tl.load(x2_ptr + n * C2 * HW + c2 * HW + hw_offs, mask=mask, other=0.0)
        mean = tl.load(mean2_ptr + c2)
        var = tl.load(var2_ptr + c2)
        w = tl.load(w2_ptr + c2)
        b = tl.load(b2_ptr + c2)
    inv_std = tl.math.rsqrt(var + eps)
    y = (x - mean) * inv_std * w + b
    tl.store(out_ptr + n * total_c * HW + c * HW + hw_offs, y, mask=mask)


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
        out = torch.empty((N, C1 + C2, H, W), device=x1.device, dtype=x1.dtype)
        BLOCK_HW = 512
        grid = (N * (C1 + C2), triton.cdiv(HW, BLOCK_HW))
        _bn_apply_cat[grid](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias, self.bn1.running_mean, self.bn1.running_var,
            self.bn2.weight, self.bn2.bias, self.bn2.running_mean, self.bn2.running_var,
            N, C1, C2, HW, self.eps,
            BLOCK_HW=BLOCK_HW,
        )
        return out
