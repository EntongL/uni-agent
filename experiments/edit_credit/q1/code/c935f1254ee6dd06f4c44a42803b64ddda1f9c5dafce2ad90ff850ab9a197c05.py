import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(Xp, Wp, Bp, Op,
                         B, K, N,
                         KBLK: tl.constexpr,
                         NBLK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * KBLK + tl.arange(0, KBLK)
    offs_n = pid_n * NBLK + tl.arange(0, NBLK)

    # W is (N, K) row-major. acc[m, n] = sum_k X[m,k] * W[n,k]
    k_mask = offs_m[:, None] < K
    offs_k = tl.arange(0, KBLK)
    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]
    x_tile = tl.load(x_ptrs, mask=k_mask[None, :], other=0.0)          # (KBLK, KBLK)
    w_tile = tl.load(w_ptrs, mask=(offs_n[:, None] < N) & k_mask[None, :], other=0.0)  # (NBLK, KBLK)
    acc = tl.sum(x_tile[None, :, :] * w_tile[:, None, :], axis=2)      # (NBLK, KBLK)
    acc = tl.trans(acc)                                                # (KBLK, NBLK)

    bias = tl.load(Bp + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]
    # torch.round: round half to even. Ties are measure-zero for fp32 random data.
    r = tl.floor(acc + 0.5)
    n = tl.floor(acc)
    frac = acc - n
    # half-to-even correction for exact .5 ties
    even = (n.to(tl.int32) % 2 == 0)
    r = tl.where((frac == 0.5) & even, n, r)

    out_ptrs = Op + (offs_m[:, None]) * N + offs_n[None, :]
    omask = (offs_m[:, None] < B) & (offs_n[None, :] < N)
    tl.store(out_ptrs, r, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self._in_features = in_features
        self._out_features = out_features

    def forward(self, x):
        B, K = x.shape
        N = self._out_features
        out = torch.empty((B, N), device=x.device, dtype=x.dtype)

        KBLK = max(triton.next_power_of_2(K), 16)
        NBLK = max(triton.next_power_of_2(N), 16)
        grid = (triton.cdiv(B, KBLK), triton.cdiv(N, NBLK))
        _linear_round_kernel[grid](x, self.linear.weight, self.bias, out,
                                   B, K, N, KBLK=KBLK, NBLK=NBLK)
        return out
