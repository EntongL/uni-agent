import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_xor_kernel(
    x_ptr, other_ptr,
    weight_ptr, bias_ptr,
    out_ptr,
    height, width, eps,
    BLOCK_HW: tl.constexpr,
):
    # each program handles one feature channel
    n = tl.program_id(0)
    hw = height * width
    # pass 1: compute mean and var
    sum_val = 0.0
    sumsq_val = 0.0
    for h0 in range(0, hw, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        mask = h_off < hw
        vals = tl.load(x_ptr + n * hw + h_off, mask=mask, other=0.0)
        sum_val += tl.sum(vals)
        sumsq_val += tl.sum(vals * vals)
    count = hw.to(tl.float32)
    mean = sum_val / count
    var = sumsq_val / count - mean * mean
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(weight_ptr + n)
    b = tl.load(bias_ptr + n)
    # pass 2: normalize and xor
    for h0 in range(0, hw, BLOCK_HW):
        h_off = h0 + tl.arange(0, BLOCK_HW)
        mask = h_off < hw
        vals = tl.load(x_ptr + n * hw + h_off, mask=mask, other=0.0)
        norm = (vals - mean) * rstd * w + b
        norm_int = norm.to(tl.int32)
        o_vals = tl.load(other_ptr + n * hw + h_off, mask=mask, other=0.0).to(tl.int32)
        result = (norm_int ^ o_vals).to(tl.float32)
        tl.store(out_ptr + n * hw + h_off, result, mask=mask)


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
        BLOCK_HW = 128
        grid = (num_features,)
        _bn2d_xor_kernel[grid](
            x, self.other,
            self.batch_norm.weight, self.batch_norm.bias,
            out,
            height, width, self.batch_norm.eps,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        return out
