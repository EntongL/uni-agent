import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gemm_relu_kernel(A, B, bias, C,
                      M, K, N,
                      BLOCK_SIZE_M: tl.constexpr,
                      BLOCK_SIZE_N: tl.constexpr,
                      BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    A_ptrs = A + offs_m[:, None] * K + offs_k[None, :]
    B_ptrs = B + offs_k[:, None] * N + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_SIZE_K):
        a = tl.load(A_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(B_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        A_ptrs += BLOCK_SIZE_K
        B_ptrs += BLOCK_SIZE_K * N

    bias_val = tl.load(bias + offs_n, mask=mask_n, other=0.0)
    acc += bias_val[None, :]

    c = tl.maximum(acc, 0.0)

    C_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    mask_c = mask_m[:, None] & mask_n[None, :]
    tl.store(C_ptrs, c, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        lin = nn.Linear(self.classes, self.embedding_dim)
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x):
        x = x.reshape(-1)
        M = x.numel()
        K = self.classes
        N = self.embedding_dim
        B = self.weight  # [N, K]
        bias = self.bias  # [N]
        C = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BLOCK_SIZE_M = 16
        BLOCK_SIZE_N = 16
        BLOCK_SIZE_K = 16

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _gemm_relu_kernel[grid](
            x, B, bias, C, M, K, N,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )
        return C
