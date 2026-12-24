import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_ne_kernel(BIAS, A, B, C, OUT,
                       M, N, K,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_2d = mask_m[:, None] & mask_n[None, :]

    A_base = A + pid_b * M * K
    B_base = B + pid_b * K * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=A.dtype.element_ty)
    for _ in tl.static_range(0, K, BLOCK_K):
        a_ptrs = A_base + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = B_base + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptrs, mask=mask_2d, other=0.0)
        b = tl.load(b_ptrs, mask=mask_2d, other=0.0)
        acc += tl.dot(a, b)

    BIAS_base = BIAS + pid_b * M * N
    C_base = C + pid_b * M * N

    bias_ptrs = BIAS_base + offs_m[:, None] * N + offs_n[None, :]
    c_ptrs = C_base + offs_m[:, None] * N + offs_n[None, :]
    bias = tl.load(bias_ptrs, mask=mask_2d, other=0.0)
    c = tl.load(c_ptrs, mask=mask_2d, other=0.0)

    x = bias + acc
    result = (x != c)

    out_ptrs = OUT + pid_b * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask_2d)


class ModelNew(nn.Module):
    def __init__(self, batch_size, M, N, K, bias_shape):
        super().__init__()
        self.batch_size = batch_size
        self.M = M
        self.N = N
        self.K = K
        self.bias = nn.Parameter(torch.randn(batch_size, M, N))

    def forward(self, A, B, C):
        Bsz, M, K = A.shape
        N = B.shape[2]
        out = torch.empty((Bsz, M, N), dtype=torch.bool, device=A.device)

        BLOCK_M = 32
        BLOCK_N = 64
        BLOCK_K = 16

        grid = (Bsz, M // BLOCK_M, N // BLOCK_N)
        _baddbmm_ne_kernel[grid](
            self.bias, A, B, C, out,
            M, N, K,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
        return out
