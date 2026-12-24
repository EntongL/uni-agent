import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(x_ptr, mean_ptr, invstd_ptr, eps, HW, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    total = tl.zeros((), dtype=tl.float32)
    total_sq = tl.zeros((), dtype=tl.float32)
    for hw in range(0, HW, BLOCK):
        offs = hw + tl.arange(0, BLOCK)
        mask = offs < HW
        x = tl.load(x_ptr + pid * HW + offs, mask=mask, other=0.0).to(tl.float32)
        total += tl.sum(x)
        total_sq += tl.sum(x * x)
    mean = total / HW
    var = total_sq / HW - mean * mean
    invstd = tl.rsqrt(var + eps)
    tl.store(mean_ptr + pid, mean)
    tl.store(invstd_ptr + pid, invstd)


@triton.jit
def _bn_apply_kernel(x1_ptr, x2_ptr, out_ptr, mean1_ptr, invstd1_ptr,
                     mean2_ptr, invstd2_ptr, weight_ptr, bias_ptr,
                     HW, C1, C2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C1 * HW)
    rem = pid % (C1 * HW)
    c = rem // HW
    hw = rem % HW
    mean = tl.load(mean1_ptr + c)
    invstd = tl.load(invstd1_ptr + c)
    w = tl.load(weight_ptr + c)
    bias = tl.load(bias_ptr + c)
    x = tl.load(x1_ptr + pid).to(tl.float32)
    y = (x - mean) * invstd * w + bias
    oc = c
    tl.store(out_ptr + (b * (C1 + C2) + oc) * HW + hw, y)


@triton.jit
def _bn_apply_kernel2(x1_ptr, x2_ptr, out_ptr, mean1_ptr, invstd1_ptr,
                      mean2_ptr, invstd2_ptr, weight_ptr, bias_ptr,
                      HW, C1, C2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (C2 * HW)
    rem = pid % (C2 * HW)
    c = rem // HW
    hw = rem % HW
    mean = tl.load(mean2_ptr + c)
    invstd = tl.load(invstd2_ptr + c)
    w = tl.load(weight_ptr + C1 + c)
    bias = tl.load(bias_ptr + C1 + c)
    x = tl.load(x2_ptr + pid).to(tl.float32)
    y = (x - mean) * invstd * w + bias
    oc = C1 + c
    tl.store(out_ptr + (b * (C1 + C2) + oc) * HW + hw, y)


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
        mean1 = torch.empty(C1, device=x1.device, dtype=torch.float32)
        invstd1 = torch.empty(C1, device=x1.device, dtype=torch.float32)
        mean2 = torch.empty(C2, device=x1.device, dtype=torch.float32)
        invstd2 = torch.empty(C2, device=x1.device, dtype=torch.float32)

        _bn_stats_kernel[(C1,)](x1, mean1, invstd1, self.eps, HW, BLOCK=1024)
        _bn_stats_kernel[(C2,)](x2, mean2, invstd2, self.eps, HW, BLOCK=1024)

        weight = torch.cat([self.weight1, self.weight2])
        bias = torch.cat([self.bias1, self.bias2])
        _bn_apply_kernel[(B * C1 * HW,)](x1, x2, out, mean1, invstd1,
                                         mean2, invstd2, weight, bias,
                                         HW, C1, C2, BLOCK=1024)
        _bn_apply_kernel2[(B * C2 * HW,)](x1, x2, out, mean1, invstd1,
                                          mean2, invstd2, weight, bias,
                                          HW, C1, C2, BLOCK=1024)
        return out
