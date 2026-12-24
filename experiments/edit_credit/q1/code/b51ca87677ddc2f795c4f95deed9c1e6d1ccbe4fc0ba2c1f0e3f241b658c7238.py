import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y, HW, BT: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, 1)
    j = tl.arange(0, BT)
    base = r * HW
    m = j < HW
    x = tl.load(X + base + i * HW + j, mask=m[None, :], other=0.0)
    e = tl.exp(2.0 * x)
    t = (e - 1.0) / (e + 1.0)
    t = tl.where(m[None, :], t, -1e30)
    mrow = tl.max(t, 1)
    e2 = tl.exp(t - mrow[:, None])
    e2 = tl.where(m[None, :], e2, 0.0)
    s = tl.sum(e2, 1)
    y = e2 / s[:, None]
    tl.store(Y + base + i * HW + j, y, mask=m[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        orig_shape = x.shape
        x = x.contiguous()
        B, N = x.shape[0], x.shape[1]
        HW = x.numel() // (B * N)
        out = torch.empty_like(x)
        x2 = x.view(B * N, HW)
        out2 = out.view(B * N, HW)
        BN = B * N
        BT = 1024
        _tanh_softmax_kernel[(BN,)](x2, out2, HW, BT=BT)
        return out.view(orig_shape)
