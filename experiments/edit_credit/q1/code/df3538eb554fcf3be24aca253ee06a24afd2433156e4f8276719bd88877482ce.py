import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr,
                     B, F, H, W,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (F * W)
    rem = pid % (F * W)
    f = rem // W
    w = rem % W

    x_base = x_ptr + b * (F * H * W) + f * (H * W)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for h in range(H):
        offs = h * W + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_base + offs).to(tl.float32)
        acc += tl.math.tanh(x)

    bias = tl.load(bias_ptr).to(tl.float32)
    out = acc + bias

    out_base = out_ptr + b * (F * W)
    tl.store(out_base + f * W + w, out.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias_shape = tuple(bias_shape)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, F, H, W = x.shape
        out = torch.empty((B, F, W), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(W)
        _tanh_sum_kernel[(B * F * W,)](
            x, self.bias, out, B, F, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
