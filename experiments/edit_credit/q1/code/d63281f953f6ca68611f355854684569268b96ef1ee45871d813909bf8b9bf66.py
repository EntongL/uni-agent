import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(
    bias_ptr, A_ptr, B_ptr, C_ptr, X_ptr, out_ptr,
    M, N, K,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    bias_b = bias_ptr + pid_b * M * N
    A_b = A_ptr + pid_b * M * K
    B_b = B_ptr + pid_b * K * N
    C_b = C_ptr + pid_b * M * N
    X_b = X_ptr + pid_b * M * N
    out_b = out_ptr + pid_b * M * N

    # A_b[m, k] -> base + m*K + k ; mask m<M (k loop bound K % BK == 0 -> safe)
    a_ptrs = A_b + offs_m[:, None] * K + offs_k[None, :]
    a_mask = (offs_m[:, None] < M)
    # B_b[k, n] -> base + k*N + n ; mask n<N
    b_ptrs = B_b + offs_k[:, None] * N + offs_n[None, :]
    b_mask = (offs_n[None, :] < N)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BK
        b_ptrs += BK * N

    bias = tl.load(bias_b + offs_m[:, None] * N + offs_n[None, :],
                   mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0).to(tl.float32)
    x32 = acc + bias
    c = tl.load(C_b + offs_m[:, None] * N + offs_n[None, :],
                mask=(offs_m[:, None] < M) & (offs_n[None, :] < N), other=0.0).to(tl.float32)

    # store fp32 X (slot 1); bool = (x32 != c) computed from fp32 values (slot 0)
    tl.store(X_b + offs_m[:, None] * N + offs_n[None, :], x32,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))
    tl.store(out_b + offs_m[:, None] * N + offs_n[None, :], (x32 != c),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        bsize = A.shape[0]
        M = A.shape[1]
        K = A.shape[2]
        N = B.shape[2]
        dev = A.device
        X = torch.empty((bsize, M, N), dtype=torch.float32, device=dev)
        out = torch.empty((bsize, M, N), dtype=torch.bool, device=dev)
        BM = 16
        BN = 32
        BK = 16
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN, bsize)
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, X, out, M, N, K,
            BM=BM, BN=BN, BK=BK,
        )
        return out, X
