import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, w1_ptr, w2_ptr, out_ptr,
                  M, N, K,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w1_ptrs = w1_ptr + offs_k[:, None] * N + offs_n[None, :]

    # acc1 = x @ W1.T
    acc1 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        a = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        b = tl.load(w1_ptrs, mask=n_mask[None, :], other=0.0)
        acc1 += tl.dot(a, b)
        x_ptrs += BLOCK_K
        w1_ptrs += BLOCK_K * N

    # activation: tanh then Hardswish (beta=0.5) = h * relu6(h+3) / 12
    # tanh(x) = 2*exp(-2x) / (1 + exp(-4x))
    e = tl.exp(-4.0 * acc1)
    th = 2.0 / (1.0 + e)
    h = th * tl.minimum(tl.maximum(th + 3.0, 0.0), 6.0) / 12.0

    w2_ptrs = w2_ptr + offs_n[:, None] * N + offs_k[None, :]

    # acc2 = h @ W2.T
    acc2 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, K, BLOCK_K):
        c = tl.load(w2_ptrs, mask=n_mask[None, :], other=0.0)
        acc2 += tl.dot(h, c)
        w2_ptrs += BLOCK_K * N

    out_ptrs = out_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc2.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.linear1 = nn.Linear(in_features, in_features)
        self.linear2 = nn.Linear(in_features, in_features)

    def forward(self, x):
        w1 = self.linear1.weight
        w2 = self.linear2.weight
        K = self.linear1.in_features
        N = self.linear2.out_features

        x2d = x.reshape(-1, K).contiguous()
        M = x2d.shape[0]

        out = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)

        BLOCK_M = min(triton.next_power_of_2(M), 128)
        BLOCK_N = 64
        BLOCK_K = 32
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _fused_kernel[grid](
            x2d, w1, w2, out,
            M, N, K,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
            num_warps=4,
        )
        return out
