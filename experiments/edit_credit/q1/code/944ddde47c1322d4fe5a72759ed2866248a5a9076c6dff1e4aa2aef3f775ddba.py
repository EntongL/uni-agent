import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr,
                     B, F, H, W,
                     BLOCK_SIZE: tl.constexpr):
    # One program per (b, hw): computes sum over dim=1 of tanh(x) + bias,
    # stored to a [B, 1, H, W] buffer (later expanded to [B, F, H, W]).
    pid = tl.program_id(0)
    b = pid // (H * W)
    hw = pid % (H * W)

    x_base = x_ptr + b * (F * H * W)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in range(F):
        offs = hw * W + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_base + k * (H * W) + offs).to(tl.float32)
        acc += tl.math.tanh(x)

    bias = tl.load(bias_ptr).to(tl.float32)
    out = acc + bias

    out_base = out_ptr + b * (H * W)
    offs = hw * W + tl.arange(0, BLOCK_SIZE)
    tl.store(out_base + offs, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = tuple(bias_shape)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty((B, 1, H, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        _tanh_sum_kernel[(B * H * W,)](
            x, self.bias, out, B, F, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # Broadcast the keepdim result across dim=1 to match the reference
        # output shape (all f-slices identical), zero-copy.
        return out.expand(B, F, H, W)
