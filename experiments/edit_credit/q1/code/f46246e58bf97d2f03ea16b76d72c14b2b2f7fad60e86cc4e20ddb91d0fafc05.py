import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _rne(v):
    # IEEE round-half-to-even of fp32 v (== torch.round == CANN golden round).
    # Built only from floor/sub. r=trunc(v+0.5); exact-half (odd integer) -> pull 1
    # toward even (away-from-zero); otherwise r. No fp16 anywhere.
    r = tl.floor(v + 0.5)
    odd = tl.floor(2.0 * r) != 2.0 * r
    ishalf = tl.abs(2.0 * v) == 1.0
    return tl.where(ishalf & odd, r + (r - tl.floor(v + 0.5)), r)


@triton.jit
def _lr_k(x_ptr, w_ptr, b_ptr, o_ptr, M, N, K, BK: tl.constexpr):
    r = tl.program_id(0)
    offs_n = tl.arange(0, N)
    offs_k = tl.arange(0, BK)
    xrow = x_ptr + r * K + offs_k
    s = tl.zeros((N, BK), dtype=tl.float32)
    for kb in range(0, K, BK):
        kbv = kb + offs_k
        mk = kbv < K
        a = tl.load(xrow + kbv, mask=mk, other=0.0)  # (BK,)
        wmat = tl.load(w_ptr + offs_n[:, None] * K + kbv[None, :],
                       mask=mk[None, :], other=0.0)  # (N, BK)
        s += wmat * a[None, :]
    acc = tl.sum(s, 1)  # (N,) fp32 elementwise K-accumulation
    acc += tl.load(b_ptr + offs_n)
    tl.store(o_ptr + r * N + offs_n, _rne(acc))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.bias_shape = tuple(bias_shape)
        self.linear = nn.Linear(self.in_features, self.out_features)
        self.bias = nn.Parameter(torch.randn(self.bias_shape))

    def forward(self, x):
        K = self.in_features
        N = self.out_features
        M = x.shape[0]
        x2 = x.reshape(M, K)
        w = self.linear.weight
        b = self.bias.reshape(N)
        o = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BK = max(16, triton.next_power_of_2(K))
        _lr_k[(M,)](x2, w, b, o, M, N, K, BK=BK)
        return o
