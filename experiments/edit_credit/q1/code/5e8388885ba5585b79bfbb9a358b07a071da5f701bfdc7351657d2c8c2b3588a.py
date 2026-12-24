import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_reduce(x_ptr, mean_ptr, var_ptr, running_mean, running_var,
               N, C, NS, NSC,
               BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr):
    c = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    offs_s = tl.arange(0, BLOCK_S)
    mask_n = offs_n < N
    mask_s = offs_s < NS
    mask = mask_n[:, None] & mask_s[None, :]
    ptrs = x_ptr + (offs_n[:, None] * C + c) * NSC + offs_s[None, :]
    p = tl.load(ptrs, mask=mask)
    pf = p.to(tl.float64)
    s1 = tl.sum(pf, 0)
    acc = tl.sum(s1)
    s2 = tl.sum(pf * pf, 0)
    acc2 = tl.sum(s2)
    n = tl.cast(N * NS, tl.float64)
    mean = acc / n
    var = (acc2 - acc * mean) / n
    dt = x_ptr.dtype.element_ty
    tl.store(mean_ptr + c, mean.to(dt))
    tl.store(var_ptr + c, var.to(dt))
    tl.store(running_mean + c, running_mean[c] * 0.9 + mean.to(dt) * 0.1)
    tl.store(running_var + c, running_var[c] * 0.9 + var.to(dt) * 0.1)


@triton.jit
def _bn_fwd(x_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, out_ptr,
            eps, alpha, C, NS, NSC,
            BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    offs_n = tl.arange(0, BLOCK_N)
    offs_s = tl.arange(0, BLOCK_S)
    mask_n = offs_n < C
    mask_s = offs_s < NS
    mask = mask_n[:, None] & mask_s[None, :]
    n = pid * BLOCK_N + offs_n
    ptrs = x_ptr + (n[:, None] * C + c) * NSC + offs_s[None, :]
    x = tl.load(ptrs, mask=mask)
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    std = tl.sqrt(var + eps)
    y = (x - mean) / std * w + b
    y = tl.where(y > 0, y, alpha * y)
    tl.store(out_ptr + (n[:, None] * C + c) * NSC + offs_s[None, :], y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-05, momentum=0.1, alpha=0.01):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps, momentum)
        self.eps = eps
        self.alpha = alpha
        self.num_features = num_features

    def forward(self, x):
        N, C, H, W = x.shape
        NS = H * W
        NSC = NS
        x = x.contiguous()
        mean = torch.empty(C, device=x.device, dtype=x.dtype)
        var = torch.empty(C, device=x.device, dtype=x.dtype)
        BN = 16
        BS = 64
        _bn_reduce[(C,)](x, mean, var, self.bn.running_mean, self.bn.running_var,
                         N, C, NS, NSC, BLOCK_N=BN, BLOCK_S=BS)
        out = torch.empty_like(x)
        BNf = 32
        BSf = 64
        grid = (triton.cdiv(C, BNf), C)
        _bn_fwd[grid](x, mean, var, self.bn.weight, self.bn.bias, out,
                      self.eps, self.alpha, C, NS, NSC,
                      BLOCK_N=BNf, BLOCK_S=BSf)
        return out
