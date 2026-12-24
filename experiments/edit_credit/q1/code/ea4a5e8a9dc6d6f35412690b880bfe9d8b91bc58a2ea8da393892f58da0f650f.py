import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr,
    weight_ptr, bias_ptr,
    out_ptr,
    batch_size, num_features, height, width, eps,
    BLOCK: tl.constexpr,
):
    # each program handles one feature channel
    # x is [N, C, H, W] (NCHW), so element [b, n, s] is at b*C*HW + n*HW + s
    n = tl.program_id(0)
    hw = height * width
    c_hw = num_features * hw  # size of one batch slice
    total = batch_size * hw
    # pass 1: compute mean
    sum_val = 0.0
    for b in range(0, batch_size):
        base = b * c_hw + n * hw
        for s0 in range(0, hw, BLOCK):
            s_off = s0 + tl.arange(0, BLOCK)
            mask = s_off < hw
            vals = tl.load(x_ptr + base + s_off, mask=mask, other=0.0)
            sum_val += tl.sum(vals)
    count = total.to(tl.float32)
    mean = sum_val / count
    # pass 2: compute variance as mean of (x - mean)^2
    var_sum = 0.0
    for b in range(0, batch_size):
        base = b * c_hw + n * hw
        for s0 in range(0, hw, BLOCK):
            s_off = s0 + tl.arange(0, BLOCK)
            mask = s_off < hw
            vals = tl.load(x_ptr + base + s_off, mask=mask, other=0.0)
            diff = vals - mean
            var_sum += tl.sum(diff * diff)
    var = var_sum / count
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + n)
    b_val = tl.load(bias_ptr + n)
    # pass 3: normalize and xor
    for b in range(0, batch_size):
        base = b * c_hw + n * hw
        for s0 in range(0, hw, BLOCK):
            s_off = s0 + tl.arange(0, BLOCK)
            mask = s_off < hw
            vals = tl.load(x_ptr + base + s_off, mask=mask, other=0.0)
            norm = (vals - mean) * rstd * w + b_val
            norm_int = norm.to(tl.int32)
            o_vals = tl.load(other_ptr + base + s_off, mask=mask, other=0.0).to(tl.int32)
            result = (norm_int ^ o_vals).to(tl.float32)
            tl.store(out_ptr + base + s_off, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self._num_features = num_features

    def forward(self, x):
        out = torch.empty_like(x)
        num_features = self._num_features
        batch_size = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        BLOCK = 256
        grid = (num_features,)
        _bn2d_xor_kernel[grid](
            x, self.other,
            self.batch_norm.weight, self.batch_norm.bias,
            out,
            batch_size, num_features, height, width, self.batch_norm.eps,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
