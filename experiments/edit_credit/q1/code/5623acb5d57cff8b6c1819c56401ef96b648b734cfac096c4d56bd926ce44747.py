import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sin_gemm_glu_kernel(X, W, Bias, Out, M, N,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    num_n = N // BN
    pid_m = pid // num_n
    pid_n = pid % num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M

    x_ptrs = X + (offs_m[:, None] * N) + offs_k[None, :]
    w_ptrs = W + (offs_k[:, None] * N) + offs_n[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, N, BK):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs)
        # y = sin(x) @ W^T ; W stored [N, N] with rows = in features
        acc += tl.dot(tl.sin(x), w)
        x_ptrs += BK
        w_ptrs += BK * N

    # acc is [BM, BN] = sin(x) @ W^T for this n-tile of full N columns
    # Full linear output has 2*N columns: [first N, last N]; GLU takes first N * sigmoid(last N)
    # Here N (in_features) = 128, linear out = 256. We compute tile of the FIRST half.
    # Need corresponding second-half tile for sigmoid.
    # Compute second half: columns N + offs_n
    offs_n2 = N + pid_n * BN + tl.arange(0, BN)
    w2_ptrs = W + (offs_k[:, None] * N) + offs_n2[None, :]
    # recompute k loop for second half
    acc2 = tl.zeros((BM, BN), dtype=tl.float32)
    x_ptrs2 = X + (offs_m[:, None] * N) + offs_k[None, :]
    for k in range(0, N, BK):
        x = tl.load(x_ptrs2, mask=m_mask[:, None], other=0.0)
        w2 = tl.load(w2_ptrs)
        acc2 += tl.dot(tl.sin(x), w2)
        x_ptrs2 += BK
        w2_ptrs += BK * N

    bias1 = tl.load(Bias + offs_n)
    bias2 = tl.load(Bias + N + offs_n)
    a = acc + bias1[None, :]
    b = acc2 + bias2[None, :]
    result = a * tl.sigmoid(b)

    out_ptrs = Out + (offs_m[:, None] * (N // 2)) + (pid_n * BN + tl.arange(0, BN))[None, :]
    tl.store(out_ptrs, result, mask=m_mask[:, None])


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features
        self.dense = nn.Linear(in_features, in_features)

    def forward(self, x):
        out = torch.empty((x.shape[0], self.in_features // 2), device=x.device, dtype=x.dtype)
        M = x.shape[0]
        N = self.in_features
        BM = 16
        BN = 32
        BK = 32
        grid = ((M // BM) * (N // BN),)
        _sin_gemm_glu_kernel[grid](
            x, self.dense.weight, self.dense.bias, out, M, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
