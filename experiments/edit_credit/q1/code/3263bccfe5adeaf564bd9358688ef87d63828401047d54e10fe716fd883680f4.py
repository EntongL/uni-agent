import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_round_matmul_kernel(
    Xp, Wp, Bp, Yp,
    I, O,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.arange(0, BM)
    col = tl.arange(0, BN)
    kk = tl.arange(0, BK)

    # row-major x [B,I] contiguous last; W [O,I] contiguous last (in i).
    # y[b,o] = sum_i x[b,i]*W[o,i] + bias[o]; W^T[i,o] = W[o,i] -> stride i = 1.
    x_base = Xp + row[:, None] * I + kk[None, :]
    w_base = Wp + col[None, :] * I + kk[:, None]

    rm = row < I
    cm = col < O
    x_mask = rm[:, None] & (kk[None, :] < I)
    w_mask = cm[None, :] & (kk[:, None] < I)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in tl.static_range(0, I, BK):
        xv = tl.load(x_base, mask=x_mask, other=0.0).to(tl.float32)
        wv = tl.load(w_base, mask=w_mask, other=0.0).to(tl.float32)
        acc = tl.dot(xv, wv, acc)
        x_base += BK
        w_base += BK

    bv = tl.load(Bp + col, mask=cm, other=0.0).to(tl.float32)
    acc = acc + bv[None, :]

    # torch.round == banker's half-to-even == fp32 rint; keep fp32 result for exact match.
    rv = tl.math.rint(acc).to(Yp.dtype.element_ty)
    tl.store(Yp + row[:, None] * O + col[None, :], rv, mask=rm[:, None] & cm[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        W = self.linear.weight.contiguous()
        bias = self.bias
        B, I = x.shape
        O = self.out_features
        y = torch.empty((B, O), dtype=x.dtype, device=x.device)
        if B == 0:
            return y
        BM = max(triton.next_power_of_2(B), 1)
        BN = max(triton.next_power_of_2(O), 1)
        BK = min(max(triton.next_power_of_2(I), 1), 64)
        _lin_round_matmul_kernel[(1, 1, 1)](
            x, W, bias, y, I, O, BM=BM, BN=BN, BK=BK)
        return y
