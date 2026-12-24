import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bmm_sub_kernel(x1, x2, out,
                    batch_size, n_vectors,
                    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    b = tl.program_id(2)

    base = b * n_vectors * n_vectors

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=x1.dtype.element_ty)
    for k in range(0, n_vectors, BLOCK_K):
        rk = k + tl.arange(0, BLOCK_K)
        x1_t = tl.load(x1 + base + rm[:, None] * n_vectors + rk[None, :])
        x2_t = tl.load(x2 + base + rk[:, None] * n_vectors + rn[None, :])
        acc += tl.dot(x1_t, x2_t)

    # x1[b, rm, rn] - x2[b, rk=rn? no, x1[b,i,j] elementwise]
    offs_sub_i = rm[:, None]
    offs_sub_j = rn[None, :]
    x1_el = tl.load(x1 + base + offs_sub_i * n_vectors + offs_sub_j)
    x2_el = tl.load(x2 + base + offs_sub_i * n_vectors + offs_sub_j)

    res = acc - (x1_el - x2_el)
    tl.store(out + base + rm[:, None] * n_vectors + rn[None, :], res)


class ModelNew(nn.Module):
    def __init__(self, batch_size, n_vectors):
        super().__init__()
        self.batch_size = batch_size
        self.n_vectors = n_vectors

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        batch_size = x1.shape[0]
        n_vectors = x1.shape[1]
        out = torch.empty_like(x1)
        BLOCK_M = 16
        BLOCK_N = 16
        BLOCK_K = 16
        grid = (triton.cdiv(n_vectors, BLOCK_M), triton.cdiv(n_vectors, BLOCK_N), batch_size)
        _bmm_sub_kernel[grid](x1, x2, out, batch_size, n_vectors,
                              BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out
