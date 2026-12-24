import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(
    x_ptr, sum_ptr, sqsum_ptr,
    num_channels, h, w,
    BLOCK_H: tl.constexpr,
):
    # Each program handles one channel; accumulate sum and sum of squares.
    ch = tl.program_id(0)
    base = x_ptr + ch * h * w
    total = tl.zeros((1,), dtype=tl.float32)
    sqtotal = tl.zeros((1,), dtype=tl.float32)
    for h0 in range(0, h, BLOCK_H):
        h_off = h0 + tl.arange(0, BLOCK_H)
        mask = h_off < h
        ptrs = base + h_off * w + tl.arange(0, w)
        m = mask & (tl.arange(0, w) < w)
        vals = tl.load(ptrs, mask=m, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        sqtotal += tl.sum(vals * vals)
    tl.store(sum_ptr + ch, total)
    tl.store(sqsum_ptr + ch, sqtotal)


@triton.jit
def _bn2d_apply_kernel(
    x_ptr, other_ptr, out_ptr, running_mean_ptr, running_var_ptr,
    weight_ptr, bias_ptr, sum_ptr, sqsum_ptr,
    num_channels, h, w, eps,
    BLOCK_H: tl.constexpr,
):
    ch = tl.program_id(0)
    s = tl.load(sum_ptr + ch)
    sq = tl.load(sqsum_ptr + ch)
    count = h * w
    mean = s / count
    var = sq / count - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)
    w_c = tl.load(weight_ptr + ch)
    b_c = tl.load(bias_ptr + ch)
    base = ch * h * w
    for h0 in range(0, h, BLOCK_H):
        h_off = h0 + tl.arange(0, BLOCK_H)
        mask = h_off < h
        ptrs = base + h_off * w + tl.arange(0, w)
        m = mask & (tl.arange(0, w) < w)
        vals = tl.load(x_ptr + ptrs, mask=m, other=0.0).to(tl.float32)
        normed = (vals - mean) * rstd * w_c + b_c
        other = tl.load(other_ptr + ptrs, mask=m, other=0).to(tl.int32)
        result = tl.bitwise_xor(normed.to(tl.int32), other).to(tl.float32)
        tl.store(out_ptr + ptrs, result, mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other = nn.Parameter(torch.randn(other_shape))
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.eps = 1e-5
        self.track_running_stats = True
        self.momentum = 0.1

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        out = torch.empty_like(x)
        sum_buf = torch.empty(c, device=x.device, dtype=torch.float32)
        sqsum_buf = torch.empty(c, device=x.device, dtype=torch.float32)
        BLOCK_H = 32
        _bn2d_stats_kernel[(c,)](
            x, sum_buf, sqsum_buf, c, h, w,
            BLOCK_H=BLOCK_H,
        )
        _bn2d_apply_kernel[(c,)](
            x, self.other, out, self.running_mean, self.running_var,
            self.weight, self.bias, sum_buf, sqsum_buf,
            c, h, w, self.eps,
            BLOCK_H=BLOCK_H,
        )
        return out
