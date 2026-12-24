import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_stats_kernel(
    x_ptr, sum_ptr, sqsum_ptr,
    h,
    BLOCK_H: tl.constexpr,
    W: tl.constexpr,
):
    # Each program handles one channel; accumulate sum and sum of squares.
    ch = tl.program_id(0)
    base = x_ptr + ch * h * W
    total = tl.zeros((1,), dtype=tl.float32)
    sqtotal = tl.zeros((1,), dtype=tl.float32)
    for h0 in range(0, h, BLOCK_H):
        h_off = h0 + tl.arange(0, BLOCK_H)
        mask = h_off < h
        ptrs = base + h_off * W + tl.arange(0, W)
        m = mask
        vals = tl.load(ptrs, mask=m, other=0.0).to(tl.float32)
        total += tl.sum(vals)
        sqtotal += tl.sum(vals * vals)
    tl.store(sum_ptr + ch, total)
    tl.store(sqsum_ptr + ch, sqtotal)


@triton.jit
def _bn2d_apply_kernel(
    x_ptr, other_ptr, out_ptr,
    weight_ptr, bias_ptr, sum_ptr, sqsum_ptr,
    h, eps,
    BLOCK_H: tl.constexpr,
    W: tl.constexpr,
):
    ch = tl.program_id(0)
    s = tl.load(sum_ptr + ch)
    sq = tl.load(sqsum_ptr + ch)
    count = h * W
    mean = s / count
    var = sq / count - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)
    w_c = tl.load(weight_ptr + ch)
    b_c = tl.load(bias_ptr + ch)
    base = ch * h * W
    for h0 in range(0, h, BLOCK_H):
        h_off = h0 + tl.arange(0, BLOCK_H)
        mask = h_off < h
        ptrs = base + h_off * W + tl.arange(0, W)
        vals = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
        normed = (vals - mean) * rstd * w_c + b_c
        other = tl.load(other_ptr + ptrs, mask=mask, other=0).to(tl.int32)
        result = tl.bitwise_xor(normed.to(tl.int32), other).to(tl.float32)
        tl.store(out_ptr + ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.other = nn.Parameter(torch.randn(other_shape))
        self.register_buffer('weight', torch.ones(num_features))
        self.register_buffer('bias', torch.zeros(num_features))
        self.eps = 1e-5

    def forward(self, x):
        x = x.contiguous()
        b, c, h, w = x.shape
        out = torch.empty_like(x)
        sum_buf = torch.empty(c, device=x.device, dtype=torch.float32)
        sqsum_buf = torch.empty(c, device=x.device, dtype=torch.float32)
        BLOCK_H = 32
        _bn2d_stats_kernel[(c,)](
            x, sum_buf, sqsum_buf, h,
            BLOCK_H=BLOCK_H, W=w,
        )
        _bn2d_apply_kernel[(c,)](
            x, self.other, out,
            self.weight, self.bias, sum_buf, sqsum_buf,
            h, self.eps,
            BLOCK_H=BLOCK_H, W=w,
        )
        return out
