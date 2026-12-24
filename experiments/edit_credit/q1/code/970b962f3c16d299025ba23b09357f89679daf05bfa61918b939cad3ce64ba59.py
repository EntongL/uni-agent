import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh(x):
    e = tl.exp(2.0 * x)
    return (e - 1.0) / (e + 1.0)


@triton.jit
def _tanh_softmax_kernel(X, Y, HW, BT: tl.constexpr):
    row = tl.program_id(0)
    base = row * HW
    mrow = tl.arange(0, BT) < HW
    x = tl.load(X + base + tl.arange(0, BT), mask=mrow, other=0.0)
    x = tl.where(mrow, x, 0.0)
    tval = _tanh(x)
    tval = tl.where(mrow, tval, -1e30)
    m = tl.max(tval, 0)
    e = tl.exp(tval - m)
    e = tl.where(mrow, e, 0.0)
    s = tl.sum(e, 0)
    y = e / s
    tl.store(Y + base + tl.arange(0, BT), y, mask=mrow)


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
