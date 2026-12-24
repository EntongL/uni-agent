import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_linear_expm1_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                              M, N, K,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W is (N, K); we need W^T[k, n] = W[n, k] -> read W[n, k] then transpose.
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        acc = tl.dot(a, tl.trans(b), acc)
        x_ptrs += BK
        w_ptrs += BK

    bias = tl.load(b_ptr + offs_n, mask=n_mask, other=0.0)
    h = acc + bias[None, :]

    silu = h * tl.sigmoid(h)
    y = tl.exp(silu) - 1.0

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, y, mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        x2 = x.contiguous()
        w = self.linear.weight
        b = self.linear.bias
        M, K = x2.shape
        N = w.shape[0]
        out = torch.empty((M, N), dtype=x2.dtype, device=x2.device)
        BM = 64
        BN = 64
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _silu_linear_expm1_kernel[grid](x2, w, b, out, M, N, K,
                                        BM=BM, BN=BN, BK=BK)
        return out
