import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _batchnorm2d_cat_kernel(
    x1_ptr, x2_ptr,
    weight1_ptr, bias1_ptr,
    weight2_ptr, bias2_ptr,
    out_ptr,
    C1, C2, HW, N, eps, BLOCK: tl.constexpr,
):
    # grid: (C1 + C2, N). Programs with c < C1 normalize x1, else x2.
    c = tl.program_id(0)
    n = tl.program_id(1)
    off = tl.arange(0, BLOCK)
    if c < C1:
        base = x1_ptr + (n * C1 + c) * HW
        w = tl.load(weight1_ptr + c)
        b = tl.load(bias1_ptr + c)
        out_base = out_ptr + (n * C1 + c) * HW
    else:
        c2 = c - C1
        base = x2_ptr + (n * C2 + c2) * HW
        w = tl.load(weight2_ptr + c2)
        b = tl.load(bias2_ptr + c2)
        out_base = out_ptr + (n * (C1 + C2) + c) * HW

    # Pass 1: compute mean and variance over the HW spatial elements.
    total = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, HW, BLOCK):
        idx = start + off
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(v)
        total_sq += tl.sum(v * v)
    mean = total / HW
    var = total_sq / HW - mean * mean
    inv_std = tl.rsqrt(var + eps)

    # Pass 2: normalize and write to the concatenated output.
    for start in range(0, HW, BLOCK):
        idx = start + off
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * inv_std * w + b
        tl.store(out_base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.eps = 1e-5
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N, C1, H, W = x1.shape
        C2 = self.num_features2
        HW = H * W
        out = torch.empty((N, C1 + C2, H, W), dtype=x1.dtype, device=x1.device)
        grid = (C1 + C2, N)
        _batchnorm2d_cat_kernel[grid](
            x1, x2,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            out,
            C1, C2, HW, N, self.eps,
            BLOCK=1024,
        )
        return out
