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

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x1_base = x1 + pid_b * N * N
    x2_base = x2 + pid_b * N * N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, N, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        a = tl.load(x1_base + rm[:, None] * N + rk[None, :])
        b = tl.load(x2_base + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, b)

    # subtract x1[b, rm, rn] - x2[b, rm, rn] elementwise
    one_rm = rm[:, None]
    one_rn = rn[None, :]
    xa = tl.load(x1_base + one_rm * N + one_rn)
    xb = tl.load(x2_base + one_rm * N + one_rn)
    result = acc - (xa - xb)

    out_base = out + pid_b * N * N
    tl.store(out_base + one_rm * N + one_rn, result)


class ModelNew(nn.Module):
    def __init__(self, batch_size, n_vectors):
        super().__init__()
        self.batch_size = batch_size
        self.n_vectors = n_vectors

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, N, _ = x1.shape
        out = torch.empty((B, N, N), device=x1.device, dtype=x1.dtype)
        BLOCK_M = min(N, 16)
        BLOCK_N = min(N, 16)
        BLOCK_K = min(N, 16)
        grid = (triton.cdiv(N, BLOCK_M), triton.cdiv(N, BLOCK_N), B)
        _bmm_sub_kernel[grid](x1, x2, out, B, N,
                              BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
        return out
