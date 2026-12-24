import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(idx, W, bias, C,
                               M, K, N,
                               BLOCK_SIZE_M: tl.constexpr,
                               BLOCK_SIZE_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    idxv = tl.load(idx + offs_m, mask=mask_m, other=0)  # int64 row class index, [M]

    # gather W[n, idx[m]] as [M, N] (broadcasting [N,1] * [1,M] over the shared tile axis)
    wcol = tl.load(W + offs_n[:, None] * K + idxv[None, :],
                   mask=mask_m[None, :], other=0.0)  # [N, M]
    row = tl.trans(wcol)  # [M, N]

    # fp32 one-hot column for embedding position n: 1.0 iff idx[m] == n
    onehot = (idxv[:, None] == offs_n[None, :]).to(tl.float32)  # [M, N]

    bias_val = tl.load(bias + offs_n, mask=mask_n, other=0.0)  # [N]

    # fp32 one-hot GEMM + bias: onehot[m,n]*W[n,idx[m]] + (1-onehot[m,n])*bias[n]
    acc = onehot * row + (1.0 - onehot) * bias_val[None, :]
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

        W = self.weight  # [N, K]
        bias = self.bias  # [N]
        C = torch.empty((M, N), dtype=torch.float32, device=dev)

        BLOCK_SIZE_M = 16
        BLOCK_SIZE_N = 64

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _onehot_linear_relu_kernel[grid](
            x, W, bias, C, M, K, N,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )
        return C
