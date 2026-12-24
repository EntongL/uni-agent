import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_dot(
    x_ptr, w_ptr, b_ptr, y_ptr,
    B, I, O,
    Bm: tl.constexpr, Om: tl.constexpr, K: tl.constexpr,
):
    pb = tl.program_id(0)
    b = pb * Bm + tl.arange(0, Bm)
    o = tl.arange(0, Om)
    k = tl.arange(0, K)
    bm = b < B
    om = o < O
    km = k < I
    xt = tl.load(x_ptr + b[:, None] * I + k[None, :], mask=bm[:, None] & km[None, :], other=0.0)
    wt = tl.load(w_ptr + o[:, None] * I + k[None, :], mask=om[:, None] & km[None, :], other=0.0)
    acc = tl.dot(tl.trans(xt), wt, out_dtype=tl.float32)
    bv = tl.load(b_ptr + o, mask=om, other=0.0)
    a = acc + bv[None, :]
    pos = a >= 0.0
    av = tl.where(pos, a, -a)
    e = tl.floor(av + 0.5)
    r = tl.where(pos, e, -e)
    tl.store(y_ptr + b[:, None] * O + o[None, :], r, mask=bm[:, None] & om[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        B, I = x.shape
        O = self.out_features
        W = self.linear.weight
        bias = self.bias
        Bm = triton.next_power_of_2(B)
        if Bm < 16:
            Bm = 16
        if Bm > 256:
            Bm = 256
        Om = triton.next_power_of_2(O)
        if Om < 16:
            Om = 16
        if Om > 1024:
            Om = 1024
        K = triton.next_power_of_2(I)
        if K < 16:
            K = 16
        if K > 1024:
            K = 1024
        y = torch.empty((B, O), dtype=x.dtype, device=x.device)
        _lin_dot[(triton.cdiv(B, Bm), 1)](x, W, bias, y, B, I, O, Bm=Bm, Om=Om, K=K)
        return y
