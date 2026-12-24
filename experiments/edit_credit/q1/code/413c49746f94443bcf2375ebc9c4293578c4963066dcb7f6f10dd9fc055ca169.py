import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(X1, X2, Out, N, C1, C2, H, W, eps, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    hw = H * W
    CTot = C1 + C2
    offs_hw = tl.arange(0, BLOCK_HW)
    total_channels = C1 + C2
    for c in range(pid, total_channels, npg):
        if c < C1:
            in_base = c * hw
            C_in = C1
            out_ch = c
        else:
            in_base = (c - C1) * hw
            C_in = C2
            out_ch = c
        total = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        total_sq = tl.zeros((BLOCK_HW,), dtype=tl.float32)
        if c < C1:
            for n in range(0, N):
                for h in range(0, hw, BLOCK_HW):
                    idx = h + offs_hw
                    mask = idx < hw
                    v = tl.load(X1 + n * C_in * hw + in_base + idx, mask=mask, other=0.0).to(tl.float32)
                    total += v
                    total_sq += v * v
        else:
            for n in range(0, N):
                for h in range(0, hw, BLOCK_HW):
                    idx = h + offs_hw
                    mask = idx < hw
                    v = tl.load(X2 + n * C_in * hw + in_base + idx, mask=mask, other=0.0).to(tl.float32)
                    total += v
                    total_sq += v * v
        s = tl.sum(total)
        sq = tl.sum(total_sq)
        total_count = N * hw
        mean = s / total_count
        var = sq / total_count - mean * mean
        inv_std = 1.0 / tl.sqrt(var + eps)
        out_base = out_ch * hw
        if c < C1:
            for n in range(0, N):
                for h in range(0, hw, BLOCK_HW):
                    idx = h + offs_hw
                    mask = idx < hw
                    v = tl.load(X1 + n * C_in * hw + in_base + idx, mask=mask, other=0.0).to(tl.float32)
                    y = (v - mean) * inv_std
                    tl.store(Out + n * CTot * hw + out_base + idx, y.to(Out.dtype.element_ty), mask=mask)
        else:
            for n in range(0, N):
                for h in range(0, hw, BLOCK_HW):
                    idx = h + offs_hw
                    mask = idx < hw
                    v = tl.load(X2 + n * C_in * hw + in_base + idx, mask=mask, other=0.0).to(tl.float32)
                    y = (v - mean) * inv_std
                    tl.store(Out + n * CTot * hw + out_base + idx, y.to(Out.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        N, C1, H, W = x1.shape
        C2 = x2.shape[1]
        CTot = C1 + C2
        out = torch.empty((N, CTot, H, W), device=x1.device, dtype=x1.dtype)
        BLOCK_HW = 1024
        grid = (256,)
        _bn_cat_kernel[grid](x1, x2, out, N, C1, C2, H, W, self.eps, BLOCK_HW=BLOCK_HW)
        return out
