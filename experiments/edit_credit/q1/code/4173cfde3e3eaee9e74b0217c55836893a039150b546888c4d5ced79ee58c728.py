import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_sub_kernel(x1_ptr, x2_ptr, out_ptr,
                    B, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    # offsets
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_base = x1_ptr + pid_b * N * N
    x2_base = x2_ptr + pid_b * N * N

    mask_m = offs_m < N
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k_range in tl.range(0, N, BLOCK_K):
        k_offset = _k_range + offs_k
        mask_k = k_offset < N
        x1_l = tl.load(x1_base + offs_m[:, None] * N + k_offset[None, :],
                       mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        x2_l = tl.load(x2_base + k_offset[:, None] * N + offs_n[None, :],
                       mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc += tl.dot(x1_l, x2_l)

    # elementwise subtraction x1 - x2 at (i, j)
    submask = mask_m[:, None] & mask_n[None, :]
    x1_elem = tl.load(x1_base + offs_m[:, None] * N + offs_n[None, :], mask=submask, other=0.0)
    x2_elem = tl.load(x2_base + offs_m[:, None] * N + offs_n[None, :], mask=submask, other=0.0)

    result = acc - (x1_elem - x2_elem)

    out_base = out_ptr + pid_b * N * N
    tl.store(out_base + offs_m[:, None] * N + offs_n[None, :], result, mask=submask)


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
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
