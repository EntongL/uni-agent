import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_reduce(x3_ptr, mean_ptr, var_ptr, running_mean, running_var,
               NNS, inv_n, rm, rv,
               BLOCK: tl.constexpr):
    # grid (C,). x3 layout (C, N*NS) contiguous; channel c slice = [c*NNS, (c+1)*NNS).
    c = tl.program_id(0)
    base = x3_ptr + c * NNS
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, NNS, BLOCK):
        m = (off + offs) < NNS
        p = tl.load(base + off + offs, mask=m).to(tl.float32)
        acc += p
        acc2 += p * p
    s = tl.sum(acc)
    s2 = tl.sum(acc2)
    mean = s * inv_n
    var = s2 * inv_n - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(var_ptr + c, var)
    rmv = tl.load(running_mean + c)
    rvv = tl.load(running_var + c)
    tl.store(running_mean + c, rmv * rm + mean * (1.0 - rm))
    tl.store(running_var + c, rvv * rv + var * (1.0 - rv))


@triton.jit
def _bn_apply(x3_ptr, mean_ptr, var_ptr, weight_ptr, bias_ptr, out3_ptr,
              eps, alpha, N, NS,
              BLOCK_S: tl.constexpr):
    # grid (C, S_tiles). x3 layout (C, N, NS) contiguous.
    # element (c, n, s) at c*(N*NS) + n*NS + s.
    c = tl.program_id(0)
    st = tl.program_id(1)
    offs_s = st * BLOCK_S + tl.arange(0, BLOCK_S)
    m_s = offs_s < NS
    mean = tl.load(mean_ptr + c)
    var = tl.load(var_ptr + c)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    std = tl.sqrt(var + eps)
    scale = w / std
    shift = b - mean * scale
    cbase = c * (N * NS)
    sbase = st * BLOCK_S
    for n in range(0, N):
        off = cbase + n * NS + sbase + tl.arange(0, BLOCK_S)
        p = tl.load(x3_ptr + off, mask=m_s).to(tl.float32)
        y = p * scale + shift
        y = tl.where(y > 0, y, alpha * y)
        tl.store(out3_ptr + off, y, mask=m_s)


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
        NNS = N * NS
        x = x.contiguous()
        # (N, C, NS) -> (C, N, NS) contiguous per-channel.
        x3 = x.view(N, C, NS).permute(1, 0, 2).contiguous()
        mean = torch.empty(C, device=x.device, dtype=x.dtype)
        var = torch.empty(C, device=x.device, dtype=x.dtype)
        inv_n = 1.0 / float(N * NS)
        keep = 1.0 - self.momentum
        _bn_reduce[(C,)](x3, mean, var, self.bn.running_mean, self.bn.running_var,
                         NNS, inv_n, keep, keep, BLOCK=1024)
        out3 = torch.empty_like(x3)
        BLOCK_S = 128
        stiles = triton.cdiv(NS, BLOCK_S)
        _bn_apply[(C, stiles)](x3, mean, var, self.bn.weight, self.bn.bias, out3,
                               self.eps, self.alpha, N, NS, BLOCK_S=BLOCK_S)
        # out3 (C, N, NS) -> (N, C, H, W)
        out = out3.permute(1, 0, 2).reshape(N, C, H, W)
        return out
