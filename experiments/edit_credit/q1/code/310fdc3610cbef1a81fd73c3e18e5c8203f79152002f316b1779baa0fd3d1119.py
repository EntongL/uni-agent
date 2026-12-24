import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, H, W,
                 N: tl.constexpr, C: tl.constexpr,
                 shift: tl.constexpr, BLOCK: tl.constexpr):
    # x: [N, C, H, W]; out: [N, C, H, W]
    # out[n,c,h,w] = x[n, (c-shift)%C, (h-shift)%H, w]
    total = N * C * H
    for idx in range(0, total, tl.num_programs(0)):
        linear = idx + tl.program_id(0)
        if linear < total:
            n = linear // (C * H)
            rem = linear - n * (C * H)
            c = rem // H
            h = rem - c * H
            sc = c - shift
            if sc < 0:
                sc = sc + C
            sh = h - shift
            if sh < 0:
                sh = sh + H
            w = tl.arange(0, BLOCK)
            mask = w < W
            vals = tl.load(x_ptr + ((n * C + sc) * H + sh) * W + w, mask=mask, other=0.0)
            tl.store(out_ptr + ((n * C + c) * H + h) * W + w, vals, mask=mask)


@triton.jit
def _bn_stats_kernel(x_ptr, sum_ptr, sumsq_ptr,
                     N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                     BLOCK: tl.constexpr):
    # per-channel sum and sumsq over (N, H, W); grid over C
    c = tl.program_id(0)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    total_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for n in range(N):
        for h in range(H):
            w = tl.arange(0, BLOCK)
            mask = w < W
            vals = tl.load(x_ptr + ((n * C + c) * H + h) * W + w, mask=mask, other=0.0)
            total += vals
            total_sq += vals * vals
    tl.store(sum_ptr + c, tl.sum(total))
    tl.store(sumsq_ptr + c, tl.sum(total_sq))


@triton.jit
def _bn_apply_kernel(x_ptr, out_ptr, sum_ptr, sumsq_ptr, weight_ptr, bias_ptr,
                     N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                     eps, BLOCK: tl.constexpr):
    total = N * C * H
    count = N * H * W
    for idx in range(0, total, tl.num_programs(0)):
        linear = idx + tl.program_id(0)
        if linear < total:
            n = linear // (C * H)
            rem = linear - n * (C * H)
            c = rem // H
            h = rem - c * H
            w = tl.arange(0, BLOCK)
            mask = w < W
            vals = tl.load(x_ptr + ((n * C + c) * H + h) * W + w, mask=mask, other=0.0)
            s = tl.load(sum_ptr + c)
            ss = tl.load(sumsq_ptr + c)
            mean = s / count
            var = ss / count - mean * mean
            rstd = tl.math.rsqrt(var + eps)
            wt = tl.load(weight_ptr + c)
            bt = tl.load(bias_ptr + c)
            out = (vals - mean) * rstd * wt + bt
            tl.store(out_ptr + ((n * C + c) * H + h) * W + w, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shift, num_features):
        super().__init__()
        self.shift = shift
        self.num_features = num_features
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        BLOCK = triton.next_power_of_2(W)
        rolled = torch.empty_like(x)
        _roll_kernel[(256,)](x, rolled, H, W,
                             N=N, C=C, shift=self.shift, BLOCK=BLOCK)
        sum_ptr = torch.empty(C, device=x.device, dtype=torch.float32)
        sumsq_ptr = torch.empty(C, device=x.device, dtype=torch.float32)
        _bn_stats_kernel[(C,)](rolled, sum_ptr, sumsq_ptr,
                               N=N, C=C, H=H, W=W, BLOCK=BLOCK)
        out = torch.empty_like(x)
        _bn_apply_kernel[(256,)](rolled, out, sum_ptr, sumsq_ptr,
                                 self.weight, self.bias,
                                 N=N, C=C, H=H, W=W, eps=self.eps, BLOCK=BLOCK)
        return out
