import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bn_fwd(x_ptr, out_ptr, weight_ptr, bias_ptr, running_mean, running_var,
            eps, alpha, momentum, N, C, NS, NT,
            BLOCK: tl.constexpr):
    # Single fused kernel on x (N, C, NS) contiguous; no transpose copy.
    # element (n, c, s) at n*(C*NS) + c*NS + s.
    c = tl.program_id(0)
    nt = tl.program_id(1)
    NNS = N * NS
    cns = c * NS
    offs = tl.arange(0, BLOCK)
    m = offs < NS

    # ---- Phase 1: full-channel reduce (redundant across NT, DRAM/L2-cached) ----
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK,), dtype=tl.float32)
    for n in range(0, N):
        base = n * (C * NS) + cns
        p = tl.load(x_ptr + base + offs, mask=m).to(tl.float32)
        acc += p
        acc2 += p * p
    inv_n = 1.0 / tl.cast(NNS, tl.float32)
    s = tl.sum(acc)
    s2 = tl.sum(acc2)
    mean = s * inv_n
    var = s2 * inv_n - mean * mean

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
    n_chunk = N // NT
    n0 = nt * n_chunk
    n1 = n0 + n_chunk
    for n in range(n0, n1):
        base = n * (C * NS) + cns
        po = tl.load(x_ptr + base + offs, mask=m).to(tl.float32)
        y = po * scale + shift
        y = tl.where(y > 0, y, alpha * y)
        tl.store(out_ptr + base + offs, y, mask=m)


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
        x = x.contiguous()
        out = torch.empty_like(x)
        NT = 4
        _bn_fwd[(C, NT)](x, out, self.bn.weight, self.bn.bias,
                         self.bn.running_mean, self.bn.running_var,
                         self.eps, self.alpha, self.momentum,
                         N, C, NS, NT, BLOCK=NS)
        return out.view(N, C, H, W)
