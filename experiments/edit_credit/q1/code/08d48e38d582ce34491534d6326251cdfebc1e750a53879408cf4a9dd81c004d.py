import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_div_kernel(X1, X2, OUT,
                    B, M, N, K,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    bb = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    x1_base = X1 + bb * (M * K)
    x2_base = X2 + bb * (K * N)

    a_ptrs = x1_base + offs_m[:, None] * K + offs_k[None, :]
    b_ptrs = x2_base + offs_k[:, None] * N + offs_n[None, :]

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask_k = offs_k < K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=(mask_m[:, None] & mask_k[None, :]), other=0.0)
        bm = tl.load(b_ptrs, mask=(mask_k[:, None] & mask_n[None, :]), other=0.0)
        acc = tl.dot(a, bm, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N

    acc = acc / 2.0

    out_ptrs = OUT + bb * (M * N) + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, acc, mask=(mask_m[:, None] & mask_n[None, :]))


def _block_for(dim):
    # power-of-2 block size in [16, 16] that is >= dim (dim <= 16 for this op)
    d = int(dim)
    p = 16
    while p < d:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B, M, K = x1.shape
        _, K2, N = x2.shape
        assert K == K2

        out = torch.empty((B, M, N), device=x1.device, dtype=torch.float32)

        BLOCK_M = _block_for(M)
        BLOCK_N = _block_for(N)
        BLOCK_K = _block_for(K)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_div_kernel[grid](x1, x2, out, B, M, N, K,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
