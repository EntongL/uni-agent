import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_broadcast_kernel(x_ptr, bias_ptr, out_ptr,
                               B, F, H, W,
                               BLOCK_SIZE: tl.constexpr):
    # One program per (b, f, hw) -> writes a full [B, F, H, W] tensor where
    # every f-slice equals sum over dim=1 of tanh(x) (the keepdim result
    # broadcast across dim=1) plus the (1,1) bias.
    pid = tl.program_id(0)
    b = pid // (F * H * W)
    rem = pid % (F * H * W)
    f = rem // (H * W)
    hw = rem % (H * W)

    x_base = x_ptr + b * (F * H * W)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for k in range(F):
        offs = hw * W + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_base + k * (H * W) + offs).to(tl.float32)
        acc += tl.math.tanh(x)

    bias = tl.load(bias_ptr).to(tl.float32)
    out = acc + bias

    out_base = out_ptr + b * (F * H * W) + f * (H * W)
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
        out = torch.empty((B, F, H, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        _tanh_sum_broadcast_kernel[(B * F * H * W,)](
            x, self.bias, out, B, F, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
