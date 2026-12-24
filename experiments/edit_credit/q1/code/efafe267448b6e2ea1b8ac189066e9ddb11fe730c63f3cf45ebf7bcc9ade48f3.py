import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, C, HW, mean_ptr, var_ptr, BLOCK_HW: tl.constexpr):
    c = tl.program_id(0)
    base = x_ptr + c * HW
    s = tl.zeros((), dtype=tl.float32)
    sq = tl.zeros((), dtype=tl.float32)
    for off in range(0, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(v)
        sq += tl.sum(v * v)
    n = HW.to(tl.float32)
    mean = s / n
    var = sq / n - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)


@triton.jit
def _bn_apply_kernel(x_ptr, mean_ptr, var_ptr, C, HW, out_ptr, BLOCK_HW: tl.constexpr):
    c = tl.program_id(0)
    hw_pid = tl.program_id(1)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    inv = 1.0 / tl.sqrt(var + 1e-5)
    base = x_ptr + c * HW
    out_base = out_ptr + c * HW
    for off in range(hw_pid * BLOCK_HW, HW, BLOCK_HW):
        idx = off + tl.arange(0, BLOCK_HW)
        mask = idx < HW
        v = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        y = (v - mean) * inv
        tl.store(out_base + idx, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cat_kernel(a_ptr, b_ptr, out_ptr, C1, C2, HW, BLOCK_HW: tl.constexpr):
    hw_pid = tl.program_id(0)
    for c in range(0, C1):
        base = a_ptr + c * HW
        obase = out_ptr + c * HW
        for off in range(hw_pid * BLOCK_HW, HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0)
            tl.store(obase + idx, v, mask=mask)
    for c in range(0, C2):
        base = b_ptr + c * HW
        obase = out_ptr + (C1 + c) * HW
        for off in range(hw_pid * BLOCK_HW, HW, BLOCK_HW):
            idx = off + tl.arange(0, BLOCK_HW)
            mask = idx < HW
            v = tl.load(base + idx, mask=mask, other=0.0)
            tl.store(obase + idx, v, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        HW = H * W
        dev = x1.device

        mean1 = torch.empty(C1, dtype=torch.float32, device=dev)
        var1 = torch.empty(C1, dtype=torch.float32, device=dev)
        mean2 = torch.empty(C2, dtype=torch.float32, device=dev)
        var2 = torch.empty(C2, dtype=torch.float32, device=dev)

        _bn_stats_kernel[(C1,)](x1, C1, HW, mean1, var1, BLOCK_HW=1024)
        _bn_stats_kernel[(C2,)](x2, C2, HW, mean2, var2, BLOCK_HW=1024)

        norm1 = torch.empty_like(x1)
        norm2 = torch.empty_like(x2)
        _bn_apply_kernel[(C1, HW // 1024)](x1, mean1, var1, C1, HW, norm1, BLOCK_HW=1024)
        _bn_apply_kernel[(C2, HW // 1024)](x2, mean2, var2, C2, HW, norm2, BLOCK_HW=1024)

        out = torch.empty(B, C1 + C2, H, W, dtype=x1.dtype, device=dev)
        _cat_kernel[(HW // 1024,)](norm1, norm2, out, C1, C2, HW, BLOCK_HW=1024)
        return out
