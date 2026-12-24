import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_sum_kernel(x_ptr, bias_ptr, out_ptr,
                     B, H, W,
                     F: tl.constexpr):
    pid = tl.program_id(0)
    HW = H * W
    b = pid // HW
    hw = pid % HW
    h = hw // W
    w = hw % W

    one = tl.arange(0, 1)
    acc = tl.zeros((1,), dtype=tl.float32)
    base = b * F * HW + hw
    for f in tl.static_range(F):
        offs = base + f * HW + one
        xv = tl.load(x_ptr + offs)
        acc += tl.math.tanh(xv)

    bias = tl.load(bias_ptr)
    res = acc + bias
    out_offs = b * HW + hw + one
    tl.store(out_ptr + out_offs, res.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        B, F, H, W = x.shape
        out = torch.empty((B, 1, H, W), dtype=x.dtype, device=x.device)
        grid = (B * H * W,)
        _tanh_sum_kernel[grid](x, self.bias, out, B, H, W, F=F)
        return out
