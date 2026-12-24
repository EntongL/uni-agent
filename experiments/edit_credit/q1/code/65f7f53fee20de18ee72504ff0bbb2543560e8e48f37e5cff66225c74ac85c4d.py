import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    M,
    K,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)

    offs_m = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pn * BLOCK_N + tl.arange(0, BLOCK_N)

    # pointer to base of batch b: x1[b] is (M, K), x2[b] is (K, N)
    x1_base = x1_ptr + b * M * K
    x2_base = x2_ptr + b * K * N

    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x1_ptr.dtype.element_ty)

    for k0 in range(0, K, BLOCK_K):
        offs_kk = k0 + offs_k
        mask_k = offs_kk < K

        a_ptrs = x1_base + offs_m[:, None] * K + offs_kk[None, :]
        b_ptrs = x2_base + offs_kk[:, None] * N + offs_n[None, :]

        a = tl.load(a_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        bmat = tl.load(b_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)

        acc += tl.dot(a, bmat)

    acc = tl.exp(acc)

    out_base = out_ptr + b * M * N
    out_ptrs = out_base + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


def _ceil16(v):
    # smallest multiple of 16 that is >= v (tl.dot requires dims >= 16)
    return ((v + 15) // 16) * 16


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        assert K == K2

        out = torch.empty((B, M, N), dtype=x1.dtype, device=x1.device)

        BLOCK_M = _ceil16(M)
        BLOCK_N = _ceil16(N)
        BLOCK_K = _ceil16(K)

        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bmm_exp_kernel[grid](
            x1,
            x2,
            out,
            M,
            K,
            N,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            BLOCK_N=BLOCK_N,
        )
        return out


# Keep a reference-shaped entry point available for tooling that inspects it.
batch_size = 16


def get_inputs():
    x1 = torch.randn(batch_size, 5, 10)
    x2 = torch.randn(batch_size, 10, 3)
    return [x1, x2]


def get_init_inputs():
    return [batch_size]
