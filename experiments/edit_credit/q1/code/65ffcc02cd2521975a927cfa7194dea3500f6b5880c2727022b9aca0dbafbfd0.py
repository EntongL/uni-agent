import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(x_ptr, y_ptr, out_ptr,
                    B, M, N, K,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Program layout: (pid_m, pid_n, pid_b). One program computes the BMxBN
    # sub-tile of the bmm result for its (m,n) block, over all batch items,
    # and accumulates its partial sum into the scalar output.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    total = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for b in tl.range(pid_b, B, tl.num_programs(2)):
        xb_base = x_ptr + b * M * K
        yb_base = y_ptr + b * K * N
        for _k in range(0, tl.cdiv(K, BK)):
            offs_k = _k * BK + tl.arange(0, BK)
            mask_k = offs_k < K
            # xb[i,k] = x[b, m_i, k]; yb[k,j] = y[b, k, n_j]
            xb = tl.load(xb_base + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            yb = tl.load(yb_base + offs_k[:, None] * N + offs_n[None, :],
                         mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            total += tl.sum(xb[:, :, None] * yb[None, :, :], 1)

    tile = tl.sum(total)
    tl.atomic_add(out_ptr, tile)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        out = torch.zeros(1, dtype=x.dtype, device=x.device)

        BM = 4
        BN = 4
        BK = 4
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN), B)
        _bmm_sum_kernel[grid](x, y, out, B, M, N, K, BM=BM, BN=BN, BK=BK)
        return out[0]
