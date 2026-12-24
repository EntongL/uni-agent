import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_sub_kernel(x1, x2, out,
                    B, N,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    base = pid_b * N * N
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, N, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        a_ptr = x1 + base + offs_m[:, None] * N + offs_k[None, :]
        b_ptr = x2 + base + offs_k[:, None] * N + offs_n[None, :]
        a = tl.load(a_ptr)
        b = tl.load(b_ptr)
        acc += tl.dot(a, b)

    # subtract x1[b, m, n] - x2[b, m, n]
    xn_offs_k_as_n = offs_n  # reuse for diagonal term indices
    # We need x1[b, m, n] where n here is offs_n (the column of output)
    idx_nm_off = base + offs_m[:, None] * N + offs_n[None, :]
    xx1 = tl.load(x1 + idx_nm_off)
    xx2 = tl.load(x2 + idx_nm_off)

    result = acc - (xx1.to(tl.float32) - xx2.to(tl.float32))
    out_ptr = out + base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptr, result)


class ModelNew(nn.Module):
    def __init__(self, batch_size, n_vectors):
        super().__init__()
        self.batch_size = batch_size
        self.n_vectors = n_vectors

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, N, _ = x1.shape
        out = torch.empty((B, N, N), device=x1.device, dtype=x1.dtype)
        BLOCK_M = min(triton.next_power_of_2(N), 16)
        BLOCK_N = min(triton.next_power_of_2(N), 16)
        BLOCK_K = min(triton.next_power_of_2(N), 16)
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_sub_kernel[grid](x1, x2, out, B, N,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
