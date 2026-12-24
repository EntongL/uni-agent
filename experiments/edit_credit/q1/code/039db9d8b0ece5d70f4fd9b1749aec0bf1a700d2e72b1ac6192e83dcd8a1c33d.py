import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, HW, C, BT: tl.constexpr):
    p = tl.program_id(0)
    n = tl.num_programs(0)
    i = tl.arange(0, C)
    j = tl.arange(0, BT)
    base = p * BT
    m = j < HW
    x = tl.load(X + i * HW + base + j, mask=m[None, :], other=0.0)
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)
    mx = tl.max(t, 1)
    ex = tl.exp(t - mx[:, None])
    s = tl.sum(ex, 1)
    y = ex / s[:, None]
    tl.store(Y + i * HW + base + j, y, mask=m[None, :])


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
        out = torch.empty_like(x)
        x2 = x.view(B * C, HW)
        out2 = out.view(B * C, HW)
        BT = 256
        _tanh_softmax_kernel[(HW // BT,)](x2, out2, HW, C, BT=BT)
        return out.view(orig_shape)
