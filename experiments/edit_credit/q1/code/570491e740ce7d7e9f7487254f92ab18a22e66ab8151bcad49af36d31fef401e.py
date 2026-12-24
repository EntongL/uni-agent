import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_stats_kernel(X, M, V, C, HW, BLOCK: tl.constexpr):
    # one program per channel; accumulate mean and var over HW
    c = tl.program_id(0)
    base = X + c * HW
    s = tl.zeros((), dtype=tl.float32)
    ss = tl.zeros((), dtype=tl.float32)
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        s += tl.sum(x)
        ss += tl.sum(x * x)
    mean = s / HW
    var = ss / HW - mean * mean
    tl.store(M + c, mean)
    tl.store(V + c, var)


@triton.jit
def _bn_apply_cat_kernel(X1, X2, M1, V1, W1, B1, M2, V2, W2, B2, Out,
                         HW, N1, N2, EPS, BLOCK: tl.constexpr):
    # output layout: [B, N1+N2, HW]; program handles one (batch, channel)
    pid = tl.program_id(0)
    c = pid % (N1 + N2)
    b = pid // (N1 + N2)
    if c < N1:
        x = X1 + (b * N1 + c) * HW
        m = tl.load(M1 + c)
        v = tl.load(V1 + c)
        w = tl.load(W1 + c)
        beta = tl.load(B1 + c)
        rstd = tl.rsqrt(v + EPS)
        y_scale = w * rstd
        y_shift = beta - m * y_scale
        out_base = Out + (b * (N1 + N2) + c) * HW
    else:
        c2 = c - N1
        x = X2 + (b * N2 + c2) * HW
        m = tl.load(M2 + c2)
        v = tl.load(V2 + c2)
        w = tl.load(W2 + c2)
        beta = tl.load(B2 + c2)
        rstd = tl.rsqrt(v + EPS)
        y_scale = w * rstd
        y_shift = beta - m * y_scale
        out_base = Out + (b * (N1 + N2) + c) * HW
    for off in range(0, HW, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < HW
        val = tl.load(x + idx, mask=mask, other=0.0).to(tl.float32)
        y = val * y_scale + y_shift
        tl.store(out_base + idx, y, mask=mask)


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
        self.register_buffer('running_mean1', torch.zeros(num_features1))
        self.register_buffer('running_var1', torch.ones(num_features1))
        self.register_buffer('running_mean2', torch.zeros(num_features2))
        self.register_buffer('running_var2', torch.ones(num_features2))
        self.register_buffer('num_batches_tracked', torch.zeros(1, dtype=torch.long))

    def forward(self, x1, x2):
        B, N1, H, W = x1.shape
        N2 = x2.shape[1]
        HW = H * W
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        m1 = torch.empty(N1, device=x1.device, dtype=torch.float32)
        v1 = torch.empty(N1, device=x1.device, dtype=torch.float32)
        m2 = torch.empty(N2, device=x2.device, dtype=torch.float32)
        v2 = torch.empty(N2, device=x2.device, dtype=torch.float32)
        _bn_stats_kernel[(N1,)](x1, m1, v1, N1, HW, BLOCK=1024)
        _bn_stats_kernel[(N2,)](x2, m2, v2, N2, HW, BLOCK=1024)
        out = torch.empty(B, N1 + N2, HW, device=x1.device, dtype=x1.dtype)
        grid = (B * (N1 + N2),)
        _bn_apply_cat_kernel[grid](x1, x2, m1, v1, self.weight1, self.bias1,
                                   m2, v2, self.weight2, self.bias2, out,
                                   HW, N1, N2, self.eps, BLOCK=1024)
        return out
