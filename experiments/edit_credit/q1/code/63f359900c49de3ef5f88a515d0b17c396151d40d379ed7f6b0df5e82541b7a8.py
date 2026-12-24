import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_abs_bias_kernel(x_ptr, bias_ptr, out_ptr,
                         batch_size, half_features, height, width,
                         BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    half_hw = half_features * height * width
    b = pid // half_hw
    r = pid % half_hw
    hw = height * width
    f = r // hw
    hw_idx = r % hw

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < hw

    left_ptr = x_ptr + b * (2 * half_features) * hw + f * hw + offs
    right_ptr = left_ptr + half_features * hw
    out_ptr_ = out_ptr + b * half_features * hw + f * hw + offs
    bias_ptr_ = bias_ptr + f

    left = tl.load(left_ptr, mask=mask)
    right = tl.load(right_ptr, mask=mask)
    sig = tl.sigmoid(right)
    val = left * sig
    val = tl.abs(val)
    # DIAGNOSTIC: no bias add, to see if offset flips sign (=> bias copied)
    tl.store(out_ptr_, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.half_features = in_features // 2
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch_size, in_features, height, width = x.shape
        half_features = self.half_features
        x = x.contiguous()
        bias = self.bias.contiguous()
        out = torch.empty((batch_size, half_features, height, width),
                          device=x.device, dtype=x.dtype)
        hw = height * width
        grid = (batch_size * half_features,)
        BLOCK_SIZE = triton.next_power_of_2(hw)
        _glu_abs_bias_kernel[grid](
            x, bias, out,
            batch_size, half_features, height, width,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
