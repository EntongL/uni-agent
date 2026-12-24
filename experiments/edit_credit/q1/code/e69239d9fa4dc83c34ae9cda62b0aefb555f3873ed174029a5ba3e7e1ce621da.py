import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_exp_kernel(
    x1_ptr, x2_ptr, out_ptr,
    M, K, N,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)

    rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    mask_m = rm < M
    mask_n = rn < N
    mask_k = rk < K

    # x1: (B, M, K)  ->  x1_ptr + b*M*K + rm*K + rk
    x1_ptrs = x1_ptr + b * M * K + rm[:, None] * K + rk[None, :]
    # x2: (B, K, N)  ->  x2_ptr + b*K*N + rk*N + rn
    x2_ptrs = x2_ptr + b * K * N + rk[:, None] * N + rn[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(x1_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        bmat = tl.load(x2_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a, bmat, acc)
        x1_ptrs += BLOCK_K
        x2_ptrs += BLOCK_K * N

    res = tl.exp(acc)

    out_ptrs = out_ptr + b * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out_ptrs, res, mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(nn.Module):
    def __init__(self, batch_size):
        super().__init__()
        self.batch_size = batch_size

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, M, K = x1.shape
        _, K2, N = x2.shape
        assert K == K2

        out = torch.empty((B, M, N), device=x1.device, dtype=torch.float32)

        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16

        grid = (B, triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _bmm_exp_kernel[grid](
            x1, x2, out,
            M, K, N,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            BLOCK_N=BLOCK_N,
        )
        return out
