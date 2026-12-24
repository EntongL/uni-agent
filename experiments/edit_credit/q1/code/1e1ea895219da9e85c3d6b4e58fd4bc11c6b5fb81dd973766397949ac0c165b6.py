import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_sum_kernel(X, Y, OUT,
                    M, K, N,
                    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    """One program handles one batch.

    x: (B, M, K)  y: (B, K, N)
    For each batch b, partial_b = sum_{i,j,k} x[b,i,k]*y[b,k,j].
    Then OUT[0] = sum over all batches of partial_b.
    """
    b = tl.program_id(0)
    base = b * M * K

    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)

    # x tile: (BLOCK_M, BLOCK_K)
    x_ptr = X + base + offs_m[:, None] * K + offs_k[None, :]
    # y tile: (BLOCK_K, BLOCK_N)
    y_ptr = Y + base + offs_k[:, None] * N + offs_n[None, :]

    xmask_m = offs_m < M
    ymask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=X.dtype.element_ty)
    for _k in tl.range(0, K, BLOCK_K):
        kmask = (offs_k + _k) < K
        xmask = xmask_m[:, None] & kmask[None, :]
        ymask = kmask[:, None] & ymask_n[None, :]
        xv = tl.load(x_ptr, mask=xmask, other=0.0)
        yv = tl.load(y_ptr, mask=ymask, other=0.0)
        acc += tl.dot(xv, yv)
        x_ptr += BLOCK_K
        y_ptr += BLOCK_K * N

    partial = tl.sum(acc)

    # reduce across all batch programs -> scalar at OUT[0]
    tl.atomic_add(OUT, partial)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        assert K == K2

        dev = x.device
        out = torch.zeros(1, dtype=x.dtype, device=dev)

        # pick block sizes; M,N are small here but keep general
        BLOCK_M = max(16, triton.next_power_of_2(M))
        BLOCK_N = max(16, triton.next_power_of_2(N))
        BLOCK_K = min(64, triton.next_power_of_2(K))

        _bmm_sum_kernel[(B,)](x, y, out, M, K, N,
                              BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_N=BLOCK_N)
        return out[0]
