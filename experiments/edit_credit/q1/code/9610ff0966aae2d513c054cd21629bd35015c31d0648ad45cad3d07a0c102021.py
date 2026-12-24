import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_gemm_glu_kernel(X, W, Bias, Out, M, in_dim, out_dim,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = out_dim // (2 * BN)
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    k_mask = offs_k < in_dim

    x_ptrs = X + (offs_m[:, None] * in_dim) + offs_k[None, :]
    wa_ptrs = W + (offs_n[:, None] * in_dim) + offs_k[None, :]
    wb_ptrs = W + ((out_dim // 2 + offs_n[:, None]) * in_dim) + offs_k[None, :]

    acc_a = tl.zeros((BM, BN), dtype=tl.float32)
    acc_b = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, in_dim, BK):
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        wa = tl.load(wa_ptrs, mask=k_mask[None, :], other=0.0)
        wb = tl.load(wb_ptrs, mask=k_mask[None, :], other=0.0)
        xs = tl.sin(x)
        acc_a += tl.dot(xs, tl.trans(wa))
        acc_b += tl.dot(xs, tl.trans(wb))
        x_ptrs += BK
        wa_ptrs += BK
        wb_ptrs += BK

    bias_a = tl.load(Bias + offs_n)
    bias_b = tl.load(Bias + (out_dim // 2) + offs_n)
    a = acc_a + bias_a[None, :]
    b = acc_b + bias_b[None, :]
    result = a * tl.sigmoid(b)

    out_ptrs = Out + (offs_m[:, None] * (out_dim // 2)) + (pid_n * BN + tl.arange(0, BN))[None, :]
    tl.store(out_ptrs, result.to(Out.dtype.element_ty), mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        x = x.reshape(-1, self.in_features)
        M = x.shape[0]
        in_dim = self.in_features
        out_dim = 2 * in_dim
        out = torch.empty((M, out_dim // 2), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 64
        BK = 128
        grid = (((M + BM - 1) // BM) * (out_dim // (2 * BN)),)
        _sin_gemm_glu_kernel[grid](
            x, self.dense.weight, self.dense.bias, out, M, in_dim, out_dim,
            BM=BM, BN=BN, BK=BK,
        )
        return out
