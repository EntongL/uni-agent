import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_sigmoid_bias_kernel(x_ptr, bias_ptr, out_ptr,
                              num_features, height, width,
                              BLOCK: tl.constexpr):
    # Each program handles one (batch, spatial) output element.
    # x layout: [batch, num_features, height, width]
    # out layout: [batch, height, width]
    hw = height * width
    idx = tl.program_id(0)
    b = idx // hw
    s = idx % hw
    base = x_ptr + b * num_features * hw + s
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for f in range(num_features):
        offs = tl.arange(0, BLOCK)
        vals = tl.load(base + f * hw + offs, mask=offs < BLOCK, other=0.0)
        total += vals
    mean = tl.sum(total) / num_features
    sig = tl.sigmoid(mean)
    bval = tl.load(bias_ptr)
    result = (sig + bval).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + idx, result)


class ModelNew(nn.Module):
    def __init__(self, num_features, bias_shape):
        super().__init__()
        self.num_features = num_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        batch = x.shape[0]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty((batch, height, width), dtype=x.dtype, device=x.device)
        grid = (batch * height * width,)
        _mean_sigmoid_bias_kernel[grid](
            x, self.bias, out,
            self.num_features, height, width,
            BLOCK=1,
        )
        return out
