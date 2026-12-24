import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_reduce(x_ptr, mean_ptr, var_ptr, running_mean, running_var,
               n_total, NS, inv_n, rm, rv,
               BLOCK_S: tl.constexpr):
    # one program per channel; channel c rows are strided by NSC = NS*C
    c = tl.program_id(0)
    # x[n, c, s] offset = ((n*C)+c)*NS + s ; for fixed c step n by C*NS
    base = x_ptr + c * NS
    stride_n = NS  # we pass x pre-transposed to (C, N*NS) contiguous: offset c*(N*NS) + (n*NS + s)
    offs = tl.arange(0, BLOCK_S)
    m = offs < NS
    p = tl.load(base + offs, mask=m)
    pf = p.to(tl.float64)
    acc = tl.sum(pf)
    acc2 = tl.sum(pf * pf)
    mean = acc * inv_n
    var = (acc2 * inv_n) - (mean * mean)
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)
    rmv = tl.load(running_mean + c)
    rvv = tl.load(running_var + c)
    tl.store(running_mean + c, rmv * rm + mean * (1.0 - rm))
    tl.store(running_var + c, rvv * rv + var * (1.0 - rv))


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
        self.momentum = momentum
        self.num_features = num_features

    def forward(self, x):
        N, C, H, W = x.shape
        NS = H * W
        NSC = NS
        x = x.contiguous()
        # transposed (C, N*NS): xt[c, n*NS+s] = x[n, c, s]
        xt = x.permute(1, 0, 2, 3).reshape(C, N * NS).contiguous()
        mean = torch.empty(C, device=x.device, dtype=x.dtype)
        var = torch.empty(C, device=x.device, dtype=x.dtype)
        n_total = N * NS
        inv_n = 1.0 / float(n_total)
        _bn_reduce[(C,)](xt, mean, var, self.bn.running_mean, self.bn.running_var,
                         n_total, NS, inv_n, 1.0 - self.momentum, 1.0 - self.momentum,
                         BLOCK_S=NS)
        out = torch.empty_like(x)
        BNf = 32
        BSf = 64
        grid = (triton.cdiv(C, BNf), C)
        _bn_fwd[grid](x, mean, var, self.bn.weight, self.bn.bias, out,
                      self.eps, self.alpha, C, NS, NSC,
                      BLOCK_N=BNf, BLOCK_S=BSf)
        return out
