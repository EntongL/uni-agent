import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, OUT,
                         C, H, W,
                         BLOCK_C: tl.constexpr):
    row = tl.program_id(0)

    base = X + row * C * H * W

    c_off = tl.arange(0, BLOCK_C)
    c_mask = c_off < C
    # vector of length C: x[row, c, 0, 0]
    v = tl.load(base + c_off * H * W, mask=c_mask, other=float("-inf"))
    # tanh via exp: tanh(x) = (e^{2x} - 1) / (e^{2x} + 1)
    e2 = tl.exp(2.0 * v)
    v = (e2 - 1.0) / (e2 + 1.0)

    m = tl.max(v, 0)
    e = tl.exp(v - m)
    s = tl.sum(e, 0)
    p = e / s

    out_base = OUT + row * C * H * W
    for hw in tl.range(H * W):
        pv = tl.sum(tl.where(c_off == (hw // W), p, 0.0), 0)
        tl.store(out_base + hw, pv)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        BLOCK_C = triton.next_power_of_2(C)
        _tanh_softmax_kernel[(B,)](x, out, C, H, W, BLOCK_C=BLOCK_C)
        return out
