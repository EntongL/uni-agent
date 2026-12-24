import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _onehot_linear_relu_kernel(x, B, bias, C,
                               M, N,
                               BLOCK_SIZE_M: tl.constexpr,
                               BLOCK_SIZE_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)

    mask_m = offs_m < M
    mask_n = offs_n < N

    # class index for each row (float); gather the matching weight row [BLOCK_M, BLOCK_N]
    idx = tl.load(x + offs_m, mask=mask_m, other=0.0)

    # B is [N, K]; value B[n, idx[m]]
    row = idx[:, None] * N + offs_n[None, :]
    gather_mask = mask_m[:, None] & mask_n[None, :]
    acc = tl.load(B + row, mask=gather_mask, other=0.0)

    bias_val = tl.load(bias + offs_n, mask=mask_n, other=0.0)
    acc += bias_val[None, :]

    c = tl.maximum(acc, 0.0)

    C_ptrs = C + offs_m[:, None] * N + offs_n[None, :]
    tl.store(C_ptrs, c, mask=gather_mask)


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
        N = self.embedding_dim
        B = self.weight  # [N, K]
        bias = self.bias  # [N]
        C = torch.empty((M, N), dtype=torch.float32, device=x.device)

        # F.one_hot(x).float() row m == weight[idx[m]] + bias; float carries same values.
        x_f = x.to(torch.float32)

        BLOCK_SIZE_M = 16
        BLOCK_SIZE_N = 64

        grid = (triton.cdiv(M, BLOCK_SIZE_M), triton.cdiv(N, BLOCK_SIZE_N))
        _onehot_linear_relu_kernel[grid](
            x_f, B, bias, C, M, N,
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
        )
        return C
