import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _linear_round_kernel(
    x_ptr, W_ptr, bias_ptr, out_ptr,
    M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N
    k_mask = offs_k < K

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    W_ptrs = W_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _k in tl.range(0, tl.cdiv(K, BK)):
        xa = tl.load(x_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0.0)
        wb = tl.load(W_ptrs, mask=(n_mask[:, None] & k_mask[None, :]), other=0.0)
        acc += tl.dot(xa, tl.trans(wb))
        x_ptrs += BK
        W_ptrs += BK

    bias_vals = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc += bias_vals[None, :]

    # round(x) to nearest integer (matches torch.round), tie resolved to even.
    iv = tl.cdiv(tl.cast(acc, tl.int32), 1)
    fr = acc - tl.floor(acc)
    r = tl.where(
        iv == iv,
        tl.floor(acc + 0.5) / 0.5,
        tl.where(fr >= 0.5, tl.floor(acc) + 1.0, tl.floor(acc)),
    )

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, r, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x2d = x.contiguous()
        M = x2d.shape[0]
        K = self.in_features
        N = self.out_features

        out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
        self._run(x2d, out, M, K, N)
        return out

    def _run(self, x2d, out, M, K, N):
        W = self.linear.weight
        bias = self.bias

        BM = min(triton.next_power_of_2(M), 64)
        BN = min(triton.next_power_of_2(N), 64)
        BK = min(triton.next_power_of_2(K), 64)
        BM = max(BM, 16)
        BN = max(BN, 16)
        BK = max(BK, 16)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _linear_round_kernel[grid](
            x2d, W, bias, out,
            M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
