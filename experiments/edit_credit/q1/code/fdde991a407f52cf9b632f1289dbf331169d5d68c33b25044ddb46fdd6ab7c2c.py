import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _bankers_round(x):
    fl = tl.floor(x + 0.5)
    cand2 = tl.floor(2.0 * x)
    is_neg = x < 0.0
    tie = is_neg & (cand2 == 2.0 * fl)
    return tl.where(tie, fl - 1.0, fl)


@triton.jit
def _linear_round_kernel(
    x_ptr, w_ptr, b_ptr, o_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _k in range(0, K, BK):
        a_ptrs = x_ptr + offs_m[:, None] * K + (offs_k[None, :] + _k)
        w_ptrs = w_ptr + offs_n[None, :] * K + (offs_k[:, None] + _k)
        a_mask = offs_m[:, None] < M
        w_mask = offs_n[None, :] < N
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        acc += tl.dot(a, w)

    acc += tl.load(b_ptr + offs_n, mask=offs_n < N, other=0.0)[None, :]

    res = _bankers_round(acc)
    o_ptrs = o_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(o_ptrs, res, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = tuple(bias_shape)
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(self.bias_shape))

    def forward(self, x):
        K = self.in_features
        N = self.out_features
        M = x.shape[0]
        x2 = x.contiguous().reshape(M, K)
        w = self.linear.weight.contiguous()
        b = self.bias.reshape(N).contiguous()
        o = torch.empty((M, N), dtype=x.dtype, device=x.device)

        BM = 16 if M < 16 else 32
        BN = 16 if N < 16 else 32
        BK = 16 if K < 16 else 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_round_kernel[grid](x2, w, b, o, M, N, K, BM=BM, BN=BN, BK=BK)
        return o
