import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_fwd(x3_ptr, out3_ptr, weight_ptr, bias_ptr, running_mean, running_var,
            eps, alpha, momentum, C, NS, NT, NNS,
            BLOCK_R: tl.constexpr, BLOCK_A: tl.constexpr):
    # Single fused kernel: per-channel reduce + normalize + leakyrelu.
    # x3 layout (C, N, NS) contiguous. N = NNS // NS. NT programs split the N axis.
    c = tl.program_id(0)
    nt = tl.program_id(1)
    N = NNS // NS
    ns_per = NS * N
    n_chunk = N // NT          # rows of N handled by this program (N divisible by NT)
    cbase = c * NNS

    # ---- Phase 1: full-channel reduce (redundant across NT, DRAM-cached) ----
    offs_r = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for off in range(0, NNS, BLOCK_R):
        m = (off + offs_r) < NNS
        p = tl.load(x3_ptr + cbase + off + offs_r, mask=m).to(tl.float32)
        acc += p
        acc2 += p * p
    inv_n = 1.0 / tl.cast(NNS, tl.float32)
    s = tl.sum(acc)
    s2 = tl.sum(acc2)
    mean = s * inv_n
    var = s2 * inv_n - mean * mean

    # running stats update (only nt==0 writes to avoid races)
    if nt == 0:
        rm = tl.load(running_mean + c)
        rv = tl.load(running_var + c)
        keep = 1.0 - momentum
        tl.store(running_mean + c, rm * keep + mean * (1.0 - keep))
        tl.store(running_var + c, rv * keep + var * (1.0 - keep))

    # ---- Phase 2: normalize + leakyrelu over this program's n-range ----
    std = tl.sqrt(var + eps)
    w = tl.load(weight_ptr + c)
    b = tl.load(bias_ptr + c)
    scale = w / std
    shift = b - mean * scale
    offs_a = tl.arange(0, BLOCK_A)
    n0 = nt * n_chunk
    n1 = n0 + n_chunk
    for n in range(n0, n1):
        off = cbase + n * NS
        for a0 in range(0, NS, BLOCK_A):
            ma = (a0 + offs_a) < NS
            xo = x3_ptr + off + a0 + offs_a
            po = tl.load(xo, mask=ma).to(tl.float32)
            y = po * scale + shift
            y = tl.where(y > 0, y, alpha * y)
            tl.store(out3_ptr + off + a0 + offs_a, y, mask=ma)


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
        x3 = x.view(N, C, NS).permute(1, 0, 2).contiguous()
        out3 = torch.empty_like(x3)
        # choose NT dividing N for parallelism
        NT = 8
        _bn_fwd[(C, NT)](x3, out3, self.bn.weight, self.bn.bias,
                         self.bn.running_mean, self.bn.running_var,
                         self.eps, self.alpha, self.momentum,
                         C, NS, NT, NNS,
                         BLOCK_R=1024, BLOCK_A=256)
        out = out3.permute(1, 0, 2).reshape(N, C, H, W)
        return out
