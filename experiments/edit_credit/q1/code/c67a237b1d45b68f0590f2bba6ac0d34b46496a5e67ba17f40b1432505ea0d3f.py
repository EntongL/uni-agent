import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(
    x_ptr,
    mean_ptr,
    rvar_ptr,
    C,
    NW,
    eps,
    BLOCK: tl.constexpr,
):
    c = tl.program_id(0)
    base = x_ptr + c * NW
    s = tl.zeros((BLOCK,), dtype=tl.float32)
    sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, NW, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < NW
        v = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
        s += v
        sq += v * v
    total = tl.sum(s)
    total_sq = tl.sum(sq)
    mean = total / NW
    var = total_sq / NW - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(rvar_ptr + c, var + eps)


@triton.jit
def _bn_apply_kernel(
    x_ptr,
    out_ptr,
    w_ptr, b_ptr,
    mean_ptr, rvar_ptr,
    C,
    HW,
    c_offset,
    total_c,
    BLOCK_HW: tl.constexpr,
):
    n = tl.program_id(0)
    c = tl.program_id(1)
    hw_start = tl.program_id(2) * BLOCK_HW
    hw_offs = hw_start + tl.arange(0, BLOCK_HW)
    mask = hw_offs < HW
    x = tl.load(x_ptr + n * C * HW + c * HW + hw_offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.load(mean_ptr + c)
    rvar = tl.load(rvar_ptr + c)
    inv_std = tl.math.rsqrt(rvar)
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    y = (x - mean) * inv_std * w + b
    tl.store(out_ptr + n * total_c * HW + (c_offset + c) * HW + hw_offs, y.to(out_ptr.dtype.element_ty), mask=mask)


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
        NW1 = N * HW
        NW2 = N * HW
        dev = x1.device
        mean1 = torch.empty(C1, device=dev, dtype=torch.float32)
        rvar1 = torch.empty(C1, device=dev, dtype=torch.float32)
        mean2 = torch.empty(C2, device=dev, dtype=torch.float32)
        rvar2 = torch.empty(C2, device=dev, dtype=torch.float32)
        _bn_stats_kernel[(C1,)](x1, mean1, rvar1, C1, NW1, self.eps, BLOCK=1024)
        _bn_stats_kernel[(C2,)](x2, mean2, rvar2, C2, NW2, self.eps, BLOCK=1024)
        out = torch.empty((N, C1 + C2, H, W), device=dev, dtype=x1.dtype)
        BLOCK_HW = 128
        _bn_apply_kernel[(N, C1, triton.cdiv(HW, BLOCK_HW))](
            x1, out, self.bn1.weight, self.bn1.bias, mean1, rvar1,
            C1, HW, 0, C1 + C2, BLOCK_HW=BLOCK_HW,
        )
        _bn_apply_kernel[(N, C2, triton.cdiv(HW, BLOCK_HW))](
            x2, out, self.bn2.weight, self.bn2.bias, mean2, rvar2,
            C2, HW, C1, C1 + C2, BLOCK_HW=BLOCK_HW,
        )
        return out
