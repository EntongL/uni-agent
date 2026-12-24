import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, invstd_ptr, eps, HW, C, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < HW
    x = tl.load(x_ptr + pid * HW + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x) / HW
    var = tl.sum(x * x) / HW - mean * mean
    invstd = tl.rsqrt(var + eps)
    tl.store(invstd_ptr + pid, invstd)
    tl.store(invstd_ptr + C + pid, mean)


@triton.jit
def _bn_apply_kernel(x1_ptr, x2_ptr, out_ptr, stats1_ptr, stats2_ptr,
                     HW, C1, C2, N1, N2, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    start = tl.program_id(0)
    for bc in range(start, N1, num_progs):
        c = bc % C1
        b = bc // C1
        offs = tl.arange(0, BLOCK)
        mask = offs < HW
        x = tl.load(x1_ptr + bc * HW + offs, mask=mask, other=0.0).to(tl.float32)
        invstd = tl.load(stats1_ptr + c)
        mean = tl.load(stats1_ptr + C1 + c)
        y = (x - mean) * invstd
        tl.store(out_ptr + (b * (C1 + C2) + c) * HW + offs, y, mask=mask)
    for bc in range(start, N2, num_progs):
        c = bc % C2
        b = bc // C2
        offs = tl.arange(0, BLOCK)
        mask = offs < HW
        x = tl.load(x2_ptr + bc * HW + offs, mask=mask, other=0.0).to(tl.float32)
        invstd = tl.load(stats2_ptr + c)
        mean = tl.load(stats2_ptr + C2 + c)
        y = (x - mean) * invstd
        tl.store(out_ptr + (b * (C1 + C2) + C1 + c) * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5

    def forward(self, x1, x2):
        B = x1.shape[0]
        C1 = self.num_features1
        C2 = self.num_features2
        HW = x1.shape[2] * x1.shape[3]
        out = torch.empty((B, C1 + C2, x1.shape[2], x1.shape[3]),
                          device=x1.device, dtype=x1.dtype)
        stats1 = torch.empty(2 * C1, device=x1.device, dtype=torch.float32)
        stats2 = torch.empty(2 * C2, device=x1.device, dtype=torch.float32)
        _bn_stats_kernel[(C1,)](x1, stats1, self.eps, HW, C1, BLOCK=1024)
        _bn_stats_kernel[(C2,)](x2, stats2, self.eps, HW, C2, BLOCK=1024)
        N1 = B * C1
        N2 = B * C2
        _bn_apply_kernel[(256,)](x1, x2, out, stats1, stats2,
                                 HW, C1, C2, N1, N2, BLOCK=1024)
        return out
