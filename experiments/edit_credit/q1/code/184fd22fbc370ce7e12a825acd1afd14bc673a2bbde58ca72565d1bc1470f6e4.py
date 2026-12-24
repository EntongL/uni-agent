import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _baddbmm_stack_kernel(
    bias_ptr, mat1_ptr, mat2_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # mat1: (B, M, K)
    mat1_ptrs = mat1_ptr + b * M * K + (offs_m[:, None] * K + offs_k[None, :])
    # mat2: (B, K, N)
    mat2_ptrs = mat2_ptr + b * K * N + (offs_k[:, None] + offs_n[None, :] * K)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(mat1_ptrs, mask=m_mask[:, None], other=0.0)
        c = tl.load(mat2_ptrs, mask=n_mask[None, :], other=0.0)
        acc += tl.dot(a, c)
        mat1_ptrs += BK
        mat2_ptrs += BK * N

    # bias: (B, M, N)
    bias_ptrs = bias_ptr + b * M * N + (offs_m[:, None] * N + offs_n[None, :])
    bias = tl.load(bias_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
    result = bias + acc

    # out: (2, B, M, N)
    out_ptrs = out_ptr + b * M * N + (offs_m[:, None] * N + offs_n[None, :])
    mask = m_mask[:, None] & n_mask[None, :]
    tl.store(out_ptrs, result, mask=mask)
    tl.store(out_ptrs + B * M * N, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, input_size, mat1_size, mat2_size):
        super().__init__()
        self.batch_size = batch_size
        self.input_size = input_size
        self.mat1_size = mat1_size
        self.mat2_size = mat2_size

    def forward(self, bias, mat1, mat2):
        B, M, K = mat1.shape
        N = mat2.shape[2]
        out = torch.empty((2, B, M, N), device=bias.device, dtype=bias.dtype)
        BM = 32
        BN = 16
        BK = 16
        grid = (M // BM, N // BN, B)
        _baddbmm_stack_kernel[grid](
            bias, mat1, mat2, out,
            B, M, K, N,
            BM=BM, BN=BN, BK=BK,
        )
        return out
