import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lin_round_bmm_kernel(x_ptr, w_ptr, b_ptr, y_ptr,
                          B, I, O,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, BM)[:, None] * I + tl.arange(0, BK)[None, :],
                mask=(tl.arange(0, BM)[:, None] < B) & (tl.arange(0, BK)[None, :] < I),
                other=0.0)
    w = tl.load(w_ptr + tl.arange(0, BN)[:, None] * I + tl.arange(0, BK)[None, :],
                mask=(tl.arange(0, BN)[:, None] < O) & (tl.arange(0, BK)[None, :] < I),
                other=0.0)
    xb = tl.reshape(x, (BM, 1, BK))
    wb = tl.reshape(w, (BN, 1, BK))
    xb = tl.permute(xb, (1, 0, 2))
    wb = tl.permute(wb, (1, 0, 2))
    p = tl.permute(tl.broadcast_to(wb, (1, BM, BN)), (0, 2, 1))
    q = tl.broadcast_to(xb, (1, BM, BN))
    p = tl.reshape(p, (BM, BN))
    q = tl.reshape(q, (BM, BN))
    acc = p * q
    acc = tl.sum(acc, axis=2)
    acc = tl.reshape(acc, (BM, BN, 1))
    bv = tl.load(b_ptr + tl.arange(0, BN), mask=(tl.arange(0, BN) < O), other=0.0)
    bv = tl.reshape(bv, (BN, 1))
    bv = tl.permute(bv, (1, 0))
    bv = tl.broadcast_to(bv, (1, BM, BN))
    bv = tl.reshape(bv, (BM, BN))
    acc = acc + bv
    r = tl.floor(acc + 0.5)
    r = tl.reshape(r, (BM, BN))
    tl.store(y_ptr + tl.arange(0, BM)[:, None] * O + tl.arange(0, BN)[None, :],
             r.to(y_ptr.dtype.element_ty),
             mask=(tl.arange(0, BM)[:, None] < B) & (tl.arange(0, BN)[None, :] < O))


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
        BK = max(triton.next_power_of_2(I), 1)
        _lin_round_bmm_kernel[(1, 1, 1)](x, W, bias, y, B, I, O, BM=BM, BN=BN, BK=BK)
        return y
