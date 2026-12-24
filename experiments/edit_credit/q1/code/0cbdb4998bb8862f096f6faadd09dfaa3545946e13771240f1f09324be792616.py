import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_hswish_linear_kernel(x_ptr, w_ptr, out_ptr,
                                M, N, K,
                                BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                                BLOCK_K: tl.constexpr):
    # x : (M, K) raw input rows
    # w : (N, K) = nn.Linear weight
    # Compute Linear(x@W) = Linear(Hardswish(Tanh(x))) and store transposed
    # so out[n, m] = sum_k hs(x[m, k]) * w[n, k]; result reshaped to (N, K).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        # tanh(x) then Hardswish(beta=0.5): hs = th * relu6(th + 3) / 12
        e = tl.exp(-4.0 * a)
        th = 2.0 / (1.0 + e)
        hs = th * tl.minimum(tl.maximum(th + 3.0, 0.0), 6.0) / 12.0
        acc += tl.dot(hs, tl.trans(b))
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    # store out[n, m] = acc[m, n]
    out_ptrs = out_ptr + offs_n[:, None] * M + offs_m[None, :]
    tl.store(out_ptrs, tl.trans(acc).to(out_ptr.dtype.element_ty),
             mask=n_mask[:, None] & m_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        w = self.linear.weight
        K = self.linear.in_features
        N = self.linear.out_features

        x2d = x.reshape(-1, K)
        M = x2d.shape[0]

        # out is (N, K); reshape to match x shape (M, K) via transpose.
        out = torch.empty((N, M), dtype=x2d.dtype, device=x2d.device)

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = 32
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _fused_hswish_linear_kernel[grid](
            x2d, w, out,
            M, N, K,
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4,
        )
        return out.t().reshape(x.shape)
