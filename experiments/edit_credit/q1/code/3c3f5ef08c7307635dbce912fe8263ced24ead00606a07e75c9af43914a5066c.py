import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_flat(x_ptr, y_ptr, B, N, HW, T, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = tl.full((), float("-inf"), tl.float32)
    s = tl.zeros((), tl.float32)
    for start in range(0, T, BLOCK):
        idx = start + offs
        ch = idx // HW
        r = idx - ch * HW
        x = tl.load(x_ptr + ch * T + r)
        e2 = tl.exp(-2.0 * x)
        t = (1.0 - e2) / (1.0 + e2)
        m = tl.maximum(m, tl.max(t))
        s += tl.sum(tl.exp(t - m))
    for start in range(0, T, BLOCK):
        idx = start + offs
        ch = idx // HW
        r = idx - ch * HW
        x = tl.load(x_ptr + ch * T + r)
        e2 = tl.exp(-2.0 * x)
        t = (1.0 - e2) / (1.0 + e2)
        out = tl.exp(t - m) / s
        tl.store(y_ptr + ch * T + r, out)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, N, H, W = x.shape
        HW = H * W
        T = B * HW
        y = torch.empty_like(x)
        BLOCK = 1024
        grid = (256,)
        _tanh_softmax_flat[grid](x, y, B, N, HW, T, BLOCK=BLOCK)
        return y
