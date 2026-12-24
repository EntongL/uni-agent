import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_sub_kernel(x1, x2, out,
                    B, N,
                    BLOCK_B: tl.constexpr, BLOCK_M: tl.constexpr,
                    BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_base = x1 + pid_b * N * N
    x2_base = x2 + pid_b * N * N

    mask_m = offs_m < N
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in tl.range(0, N, BLOCK_K):
        a_ptrs = x1_base + (offs_m[:, None] * N) + (offs_k[None, :] + _k)
        b_ptrs = x2_base + ((offs_k[:, None] + _k) * N) + offs_n[None, :]
        mask_k = (offs_k + _k) < N
        a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0.)
        acc += tl.dot(a, b)

    # subtract elementwise x1[b, m, n] - x2[b, m, n]
    sub_ptrs_off = offs_m[:, None] * N + offs_n[None, :]
    xa = tl.load(x1_base + sub_ptrs_off, mask=mask_m[:, None] & mask_n[None, :], other=0.)
    xb = tl.load(x2_base + sub_ptrs_off, mask=mask_m[:, None] & mask_n[None, :], other=0.)
    result = acc - (xa - xb)

    out_base = out + pid_b * N * N
    c_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, result, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, batch_size, n_vectors):
        super().__init__()
        self.batch_size = batch_size
        self.n_vectors = n_vectors

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, N, _ = x1.shape
        out = torch.empty((B, N, N), device=x1.device, dtype=x1.dtype)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_sub_kernel[grid](x1, x2, out, B, N,
                              BLOCK_B=BLOCK_M, BLOCK_M=BLOCK_M,
                              BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
