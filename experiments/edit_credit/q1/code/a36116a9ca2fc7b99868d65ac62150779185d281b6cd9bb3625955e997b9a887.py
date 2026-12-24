import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, HW, C, CT: tl.constexpr):
    r = tl.program_id(0)
    j = tl.arange(0, CT)
    base = r * HW
    m = j < C
    x = tl.load(X + base + j, mask=m, other=float("-inf"))
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)
    t = tl.where(m, t, float("-inf"))
    mx = tl.max(t, 0)
    e2 = tl.exp(t - mx)
    e2 = tl.where(m, e2, 0.0)
    s = tl.sum(e2, 0)
    y = e2 / s
    tl.store(Y + base + j, y, mask=m)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        ndim = x.dim()
        if ndim == 4:
            B, C, H, W = x.shape
        else:
            B, C = x.shape[0], x.shape[1]
            H, W = 1, 1
        HW = H * W
        R = B * HW
        out = torch.empty_like(x)
        x2 = x.view(R, C)
        out2 = out.view(R, C)
        CT = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(R,)](x2, out2, HW, C, CT=CT)
        return out.view(orig_shape)
