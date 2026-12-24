import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(x1_ptr, x2_ptr, out_ptr, weight_ptr, bias_ptr,
                   HW, C1, C2, N1, N2, eps, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    start = tl.program_id(0)
    # x1: (B, C1, HW)
    for bc in range(start, N1, num_progs):
        c = bc % C1
        offs = tl.arange(0, BLOCK)
        mask = offs < HW
        x = tl.load(x1_ptr + bc * HW + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x) / HW
        var = tl.sum(x * x) / HW - mean * mean
        invstd = tl.rsqrt(var + eps)
        w = tl.load(weight_ptr + c)
        bias = tl.load(bias_ptr + c)
        y = (x - mean) * invstd * w + bias
        b = bc // C1
        tl.store(out_ptr + (b * (C1 + C2) + c) * HW + offs, y, mask=mask)
    # x2: (B, C2, HW)
    for bc in range(start, N2, num_progs):
        c = bc % C2
        offs = tl.arange(0, BLOCK)
        mask = offs < HW
        x = tl.load(x2_ptr + bc * HW + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x) / HW
        var = tl.sum(x * x) / HW - mean * mean
        invstd = tl.rsqrt(var + eps)
        w = tl.load(weight_ptr + C1 + c)
        bias = tl.load(bias_ptr + C1 + c)
        y = (x - mean) * invstd * w + bias
        b = bc // C2
        tl.store(out_ptr + (b * (C1 + C2) + C1 + c) * HW + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.eps = 1e-5
        self.register_buffer('weight1', torch.ones(num_features1))
        self.register_buffer('bias1', torch.zeros(num_features1))
        self.register_buffer('weight2', torch.ones(num_features2))
        self.register_buffer('bias2', torch.zeros(num_features2))

    def forward(self, x1, x2):
        B = x1.shape[0]
        C1 = self.num_features1
        C2 = self.num_features2
        HW = x1.shape[2] * x1.shape[3]
        out = torch.empty((B, C1 + C2, x1.shape[2], x1.shape[3]),
                          device=x1.device, dtype=x1.dtype)
        weight = torch.cat([self.weight1, self.weight2])
        bias = torch.cat([self.bias1, self.bias2])
        N1 = B * C1
        N2 = B * C2
        _bn_cat_kernel[(256,)](x1, x2, out, weight, bias,
                               HW, C1, C2, N1, N2, self.eps, BLOCK=1024)
        return out
