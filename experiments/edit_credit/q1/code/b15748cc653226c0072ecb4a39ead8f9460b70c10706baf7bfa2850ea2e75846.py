import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, out_ptr,
                     B, F, H, W,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (H * W)
    hw = pid % (H * W)

    x_base = x_ptr + b * (F * H * W)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for f in range(F):
        offs = hw * W + tl.arange(0, BLOCK_SIZE)
        x = tl.load(x_base + f * (H * W) + offs).to(tl.float32)
        acc += tl.math.tanh(x)

    out_base = out_ptr + b * (H * W)
    tl.store(out_base + hw * W + tl.arange(0, BLOCK_SIZE), acc.to(out_ptr.dtype.element_ty))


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
            x, out, B, F, H, W,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # Add the learned bias (a (1,1) parameter) in eager; value read on host
        # so it is always correct regardless of parameter device placement.
        out += self.bias
        return out
