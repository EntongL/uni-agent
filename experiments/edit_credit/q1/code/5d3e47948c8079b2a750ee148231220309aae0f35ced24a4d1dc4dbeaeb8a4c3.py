import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_matmul_mul_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    x_stride_m,
    w_stride_n,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # x is (M, K): element (m, k) at m * x_stride_m + k
    x_ptrs = x_ptr + offs_m[:, None] * x_stride_m + offs_k[None, :]
    # w is (N, K): element (n, k) at n * w_stride_n + k
    w_ptrs = w_ptr + offs_n[:, None] * w_stride_n + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0)
    acc = acc * bias[None, :]

    # triu on the 2D (M, N) result: keep where col index >= row index
    triu_mask = offs_n[None, :] >= offs_m[:, None]
    acc = tl.where(triu_mask, acc, 0.0)

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        w = self.weight.contiguous()
        bias = self.bias.contiguous()
        M = x.shape[0]
        K = self.in_features
        N = self.out_features

        out = torch.empty((M, N), device=x.device, dtype=x.dtype)

        BM = 16
        BN = 16
        BK = max(16, triton.next_power_of_2(K))
        BK = min(BK, K)

        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _triu_matmul_mul_kernel[grid](
            x, w, bias, out, M, N, K, x.stride(0), w.stride(0),
            BM=BM, BN=BN, BK=BK,
        )
        return out
