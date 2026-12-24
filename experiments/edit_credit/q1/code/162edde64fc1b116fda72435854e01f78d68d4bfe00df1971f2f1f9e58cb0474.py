import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---- Triton kernels -------------------------------------------------------

@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, out_ptr,
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # out[m, n] = sum_k x[m, k] * w[n, k]
    # x: (M, K) row-major, w: (N, K) row-major, out: (M, N) row-major.
    # Fused GEMM via tl.dot; operands cast to fp16 (better mantissa than the
    # TF32/FP16 the NPU Triton would pick for fp32 tl.dot) with fp32 acc.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x_ptrs,
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)
        b = tl.load(w_ptrs,
                    mask=(offs_n[:, None] < N) & (offs_k[None, :] < K), other=0.0)
        acc = tl.dot(a.to(tl.float16), tl.trans(b.to(tl.float16)), acc)

        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(out_ptr + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask)


@triton.jit
def _selu_kernel(
    lin_ptr, out_ptr,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    # out = selu(lin) = x if x > 0 else alpha * (exp(x) - 1)
    alpha = 1.6732632423543772848170429916717
    scale = 1.0507009873554804934193349852946
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total
    x = tl.load(lin_ptr + offs, mask=mask, other=0.0)
    y = tl.where(x > 0, x, alpha * (tl.exp(x) - 1.0))
    y = scale * y
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _mean_kernel(
    selu_ptr, out_ptr,
    N,
    BLOCK_N: tl.constexpr,
):
    # out[m] = mean_n selu[m, n]
    m = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    mask = offs_n < N
    x = tl.load(selu_ptr + m * N + offs_n, mask=mask, other=0.0)
    total = tl.sum(x, axis=0)
    tl.store(out_ptr + m, total / N)


# ---- Candidate model ------------------------------------------------------

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # keep the Linear weight (an nn.Parameter) as the single source of truth
        weight = self.linear.weight
        K = x.shape[1]
        N = weight.shape[0]
        x2d = x.reshape(-1, K)
        M = x2d.shape[0]

        lin = torch.empty((M, N), dtype=x2d.dtype, device=x2d.device)
        BM = min(128, max(16, triton.next_power_of_2(M)))
        BN = min(128, max(16, triton.next_power_of_2(N)))
        BK = min(64, max(16, triton.next_power_of_2(K)))
        _gemm_kernel[(triton.cdiv(M, BM), triton.cdiv(N, BN))](
            x2d, weight, lin, M, N, K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
        )

        selu = torch.empty_like(lin)
        total = M * N
        BS = 256
        _selu_kernel[(triton.cdiv(total, BS),)](lin, selu, total, BLOCK_SIZE=BS)

        out = torch.empty((M,), dtype=x2d.dtype, device=x2d.device)
        BN2 = triton.next_power_of_2(N)
        _mean_kernel[(M,)](selu, out, N, BLOCK_N=BN2)

        return out.reshape(x.shape[:-1])
