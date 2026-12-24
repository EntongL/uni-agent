import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr, in_features, hw):
    # each program handles one (batch, height*width) output element
    idx = tl.program_id(0)
    batch = idx // hw
    spatial = idx % hw
    # x layout: (batch, in_features, height, width) contiguous
    # element (batch, f, spatial) is at batch*in_features*hw + f*hw + spatial
    base = x_ptr + batch * in_features * hw + spatial
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    for f in range(0, in_features):
        vals = tl.load(base + f * hw)
        total += tl.math.tanh(vals)
    bias = tl.load(bias_ptr)
    tl.store(out_ptr + idx, total + bias)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.height = 32
        self.width = 32
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        batch = x.shape[0]
        hw = self.height * self.width
        out = torch.empty((batch, 1, self.height, self.width),
                          device=x.device, dtype=x.dtype)
        _tanh_sum_kernel[(batch * hw,)](
            x, self.bias, out, self.in_features, hw,
        )
        return out
