import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(Xp, Wp, Bp, Op,
                         B, K, N,
                         MBLK: tl.constexpr,
                         NBLK: tl.constexpr,
                         KBLK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * MBLK + tl.arange(0, MBLK)   # rows (batch dim)
    offs_n = pid_n * NBLK + tl.arange(0, NBLK)   # cols (out_features)
    offs_k = tl.arange(0, KBLK)                  # reduction (in_features)

    m_mask = offs_m < B
    n_mask = offs_n < N
    k_mask = offs_k < K

    # x: (M, K)  -> Xp[m, k]
    x_ptrs = Xp + offs_m[:, None] * K + offs_k[None, :]
    x_tile = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)  # (M, K)

    # w: W is (N, K) row-major -> Wp[n, k]
    w_ptrs = Wp + offs_n[:, None] * K + offs_k[None, :]
    w_tile = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)  # (N, K)

    # acc[m, n] = sum_k x[m, k] * w[n, k]
    prod = x_tile[:, None, :] * w_tile[None, :, :]      # (M, N, K)
    acc = tl.sum(prod, axis=2)                          # (M, N)

    bias = tl.load(Bp + offs_n, mask=n_mask, other=0.0)
    acc = acc + bias[None, :]

    # torch.round: round half to even (ties measure-zero for fp32 random data)
    fl = tl.floor(acc + 0.5)
    n0 = tl.floor(acc)
    frac = acc - n0
    even = (n0.to(tl.int32) % 2 == 0)
    r = tl.where((frac == 0.5) & even, n0, fl)

    out_ptrs = Op + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, r, mask=m_mask[:, None] & n_mask[None, :])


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

        MBLK = max(triton.next_power_of_2(B), 16)
        NBLK = max(triton.next_power_of_2(N), 16)
        KBLK = max(triton.next_power_of_2(K), 16)
        grid = (triton.cdiv(B, MBLK), triton.cdiv(N, NBLK))
        _linear_round_kernel[grid](x, self.linear.weight, self.bias, out,
                                   B, K, N, MBLK=MBLK, NBLK=NBLK, KBLK=KBLK)
        return out
