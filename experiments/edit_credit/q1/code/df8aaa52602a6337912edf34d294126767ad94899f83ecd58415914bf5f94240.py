import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_tanh_hardswish_linear_kernel(X, W, B, OUT, M, N, K,
                                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_ptrs = X + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = W + offs_n[:, None] * K + offs_k[None, :]
    for _k in range(0, K, BK):
        k_mask = offs_k < K
        # elementwise: h = hardswish(tanh(x)), computed on the fly for this x tile
        x = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        t = 2.0 * tl.sigmoid(2.0 * x) - 1.0          # tanh(x)
        g = tl.minimum(tl.maximum(t + 3.0, 0.0), 6.0) # clamp(t+3, 0, 6)
        h = (t * g) * (1.0 / 6.0)                     # hardswish(t)
        # out[m,n] = sum_k h[m,k]*W[n,k]  (F.linear: x @ W^T + b)
        wm = tl.load(w_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(h, tl.trans(wm))
        x_ptrs += BK
        w_ptrs += BK

    b = tl.load(B + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    acc += b[None, :]

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc.to(X.dtype.element_ty),
             mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # Single fused Triton kernel: tanh + hardswish elementwise fused into the
        # linear GEMM (out = hardswish(tanh(x)) @ W^T + b).
        orig_shape = x.shape
        M, K = x.shape
        N = K  # linear maps in_features -> in_features
        W = self.linear.weight
        b = self.linear.bias
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        # Fixed tiling (M, N, K are the task's fixed 64 / 128 / 128 dims).
        BM = 64
        BN = 64
        BK = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_tanh_hardswish_linear_kernel[grid](x, W, b, out, M, N, K,
                                                  BM=BM, BN=BN, BK=BK)
        return out.reshape(orig_shape)
