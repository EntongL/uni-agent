import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr, running_mean_ptr, running_var_ptr,
    weight_ptr, bias_ptr, out_ptr,
    num_features, height, width, eps,
    BLOCK_N: tl.constexpr, BLOCK_HW: tl.constexpr,
):
    # grid over (num_features // BLOCK_N, 1)
    n0 = tl.program_id(0) * BLOCK_N
    # spatial size
    hw = height * width
    # accumulate sum and sum of squares over the spatial dim for each feature
    sum_val = tl.zeros([BLOCK_N], dtype=tl.float32)
    sumsq_val = tl.zeros([BLOCK_N], dtype=tl.float32)
    total = hw
    for h0 in range(0, total, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        mask = h_off < total
        ptrs = x_ptr + (n0 + tl.arange(0, BLOCK_N))[:, None] * hw + h_off[None, :]
        vals = tl.load(ptrs, mask=mask[None, :], other=0.0)
        sum_val += tl.sum(vals, axis=1)
        sumsq_val += tl.sum(vals * vals, axis=1)
    count = total.to(tl.float32)
    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    # normalize and xor
    for h0 in range(0, total, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        mask = h_off < total
        ptrs = x_ptr + (n0 + tl.arange(0, BLOCK_N))[:, None] * hw + h_off[None, :]
        vals = tl.load(ptrs, mask=mask[None, :], other=0.0)
        w = tl.load(weight_ptr + n0 + tl.arange(0, BLOCK_N))
        b = tl.load(bias_ptr + n0 + tl.arange(0, BLOCK_N))
        norm = (vals - mean[:, None]) * rstd[:, None] * w[:, None] + b[:, None]
        norm_int = norm.to(tl.int32)
        o_ptrs = other_ptr + (n0 + tl.arange(0, BLOCK_N))[:, None] * hw + h_off[None, :]
        o_vals = tl.load(o_ptrs, mask=mask[None, :], other=0)
        result = (norm_int ^ o_vals).to(tl.float32)
        out_ptrs = out_ptr + (n0 + tl.arange(0, BLOCK_N))[:, None] * hw + h_off[None, :]
        tl.store(out_ptrs, result, mask=mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))
        self._num_features = num_features

    def forward(self, x):
        out = torch.empty_like(x)
        num_features = self._num_features
        height = x.shape[2]
        width = x.shape[3]
        BLOCK_N = 64
        BLOCK_HW = 256
        grid = (num_features // BLOCK_N,)
        _bn2d_xor_kernel[grid](
            x, self.other,
            self.batch_norm.running_mean, self.batch_norm.running_var,
            self.batch_norm.weight, self.batch_norm.bias,
            out,
            num_features, height, width, self.batch_norm.eps,
            BLOCK_N=BLOCK_N, BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
