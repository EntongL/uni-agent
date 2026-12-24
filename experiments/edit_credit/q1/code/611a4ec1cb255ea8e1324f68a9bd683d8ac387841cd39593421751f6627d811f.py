import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr,
                      in_features, height, width,
                      BLOCK: tl.constexpr):
    # each program handles one (batch, height, width) output element
    hw = height * width
    idx = tl.program_id(0)
    bw = idx % hw
    batch = idx // hw
    # sum over in_features at fixed (batch, :, bw)
    base = x_ptr + (batch * in_features) * hw + bw
    total = tl.zeros((1,), dtype=x_ptr.dtype.element_ty)
    for i in range(0, in_features, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < in_features
        vals = tl.load(base + offs * hw, mask=mask, other=0.0)
        total += tl.sum(tl.math.tanh(vals))
    bias = tl.load(bias_ptr)
    tl.store(out_ptr + idx + tl.arange(0, 1), total + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch, 1, height, width), device=x.device, dtype=x.dtype)
        BLOCK = 32
        _tanh_sum_kernel[(batch * height * width,)](
            x, self.bias, out,
            self.in_features, height, width,
            BLOCK=BLOCK,
        )
        return out
