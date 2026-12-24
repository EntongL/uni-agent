import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_kernel(idx, OH, M, K, BLOCK_SIZE_M: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_k = tl.arange(0, K)
    mask_m = offs_m < M

    sel = tl.load(idx + offs_m, mask=mask_m, other=0)
    sel = sel.to(tl.int32)
    oh = (offs_m[:, None] == sel[:, None]) & mask_m[:, None]

    OH_ptrs = OH + offs_m[:, None] * K + offs_k[None, :]
    tl.store(OH_ptrs, oh.to(tl.float32), mask=mask_m[:, None])


@triton.jit
def _gemm_relu_kernel(OH, W, bias, C,
                      M, K, N,
                      BLOCK_SIZE_M: tl.constexpr,
                      BLOCK_SIZE_N: tl.constexpr,
                      BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    mask_m = offs_m < M
    mask_n = offs_n < N

    OH_ptrs = OH + offs_m[:, None] * K + offs_k[None, :]
    W_ptrs = W + offs_k[:, None] * N + offs_n[None, :]

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _k in range(0, K, BLOCK_SIZE_K):
        a = tl.load(OH_ptrs, mask=mask_m[:, None], other=0.0)
        b = tl.load(W_ptrs, mask=mask_n[None, :], other=0.0)
        acc += tl.dot(a, b)
        OH_ptrs += BLOCK_SIZE_K
        W_ptrs += BLOCK_SIZE_K * N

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
        dev = x.device

        OH = torch.empty((M, K), dtype=torch.float32, device=dev)
        W = self.weight  # [N, K]
        bias = self.bias  # [N]
        C = torch.empty((M, N), dtype=torch.float32, device=dev)

        _onehot_kernel[(triton.cdiv(M, 16),)](
            x, OH, M, K, BLOCK_SIZE_M=16)

        _gemm_relu_kernel[(triton.cdiv(M, 16), triton.cdiv(N, 16))](
            OH, W, bias, C, M, K, N,
            BLOCK_SIZE_M=16, BLOCK_SIZE_N=16, BLOCK_SIZE_K=16)

        return C
