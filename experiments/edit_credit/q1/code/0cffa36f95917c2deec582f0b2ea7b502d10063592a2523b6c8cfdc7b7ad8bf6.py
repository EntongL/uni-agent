import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                  M, N, K,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    # W stored [N, K], row-major; out[m, n] = sum_k act(x[m,k]) * W[n,k]
    w_ptrs = w_ptr + offs_n[None, :] * K + offs_k[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    m_mask = offs_m < M
    n_mask = offs_n < N

    for _ in range(0, tl.cdiv(K, BK)):
        xv = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        # tanh then hardswish
        t = tl.math.tanh(xv)
        a = t * tl.maximum(tl.minimum(t + 3.0, 6.0), 0.0) / 6.0
        w = tl.load(w_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a.to(tl.float32), w.to(tl.float32))
        x_ptrs += BK
        w_ptrs += BK

    b_ptrs = b_ptr + offs_n
    b = tl.load(b_ptrs, mask=n_mask, other=0.0)
    acc += b[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(x_ptr.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        M, K = x.shape
        N = self.in_features
        W = self.linear.weight
        B = self.linear.bias

        x1 = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM, BN, BK = 32, 32, 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_kernel[grid](x1, W, B, out, M, N, K,
                            BM=BM, BN=BN, BK=BK)
        return out
