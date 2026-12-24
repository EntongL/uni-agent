import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr,
                     B, F, H, W,
                     BLOCK_F: tl.constexpr,
                     BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    hw = pid % (H * W)

    f_offsets = tl.arange(0, BLOCK_F)
    hw_offsets = tl.arange(0, BLOCK_HW)

    f_mask = f_offsets < F
    hw_mask = hw_offsets < BLOCK_HW

    # base address for this (b, *, hw) slice; strides:
    #   dim0 (batch) = F * H * W, dim1 (features) = H * W,
    #   dim2 (height) = W, dim3 (width) = 1
    base = x_ptr + b * F * H * W + hw
    ptrs = base + f_offsets[:, None] * H * W + hw_offsets[None, :]
    mask = f_mask[:, None] & hw_mask[None, :]

    x = tl.load(ptrs, mask=mask, other=0.0)
    s = tl.sum(tl.math.tanh(x), axis=0)  # shape (BLOCK_HW,)

    # bias is a scalar (shape (1, 1)) broadcast over everything
    bias_val = tl.load(bias_ptr)

    out_ptrs = out_ptr + b * H * W + hw_offsets
    tl.store(out_ptrs, s + bias_val, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.tanh = nn.Tanh()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)

        BLOCK_F = triton.next_power_of_2(F)
        BLOCK_HW = triton.next_power_of_2(W)
        grid = (B * H * W,)
        _tanh_sum_kernel[grid](x, self.bias, out, B, F, H, W,
                               BLOCK_F=BLOCK_F, BLOCK_HW=BLOCK_HW)
        return out
