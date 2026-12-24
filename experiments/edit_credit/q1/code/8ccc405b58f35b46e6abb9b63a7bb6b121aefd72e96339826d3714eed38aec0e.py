import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_count_nonzero_kernel(
    X_ptr, Y_ptr, Out_ptr,
    M, K, N,
    REDUCE_DIM: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # One program owns the whole batch dim (small). It computes the full batched
    # product P[b, m, n] = sum_k X[b, m, k] * Y[b, k, n] with explicit per-element
    # arithmetic (no tl.dot) and counts the nonzero entries of each P[b, m, n]
    # vector along the configured reduction axis.
    m_base = tl.program_id(0)
    n_base = tl.program_id(1)

    offs_m = m_base * BM + tl.arange(0, BM)
    offs_n = n_base * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    m_ok = offs_m < M
    n_ok = offs_n < N
    k_ok = offs_k < K
    b_ok = tl.arange(0, BM) < M

    mcol = offs_m[None, :, None]
    ncol = offs_n[None, :, None]
    kcol = offs_k[None, None, :]

    acc = tl.zeros((BM, BM, BN), dtype=tl.float32)
    for b in tl.range(0, M):
        bx = X_ptr + b * M * K + offs_m * K + offs_k
        by = Y_ptr + b * K * N + offs_k * N + offs_n
        bxv = (b < M) & m_ok & k_ok
        byv = (b < M) & k_ok & n_ok
        x3 = tl.load(bx, mask=bxv, other=0.0)
        y3 = tl.load(by, mask=byv, other=0.0)
        p3 = tl.sum(x3[:, None, :] * y3[None, :, :], 2)
        nz = (p3 != 0.0).to(tl.float32)
        acc += tl.where(b_ok[:, None, None], nz, 0.0)

    if REDUCE_DIM == 2:
        counts = tl.sum(acc, 2)
        row = m_ok & b_ok
        tl.store(Out_ptr + offs_m, counts, mask=row)
    elif REDUCE_DIM == 1:
        counts = tl.sum(acc, 1)
        tl.store(Out_ptr + offs_n, counts, mask=n_ok)
    else:
        counts = tl.sum(acc, 0)
        tl.store(Out_ptr + m_base * BM + tl.arange(0, BM), counts, mask=m_ok)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        N = y.shape[2]
        dim = self.dim
        dev = x.device
        out_dtype = torch.int64

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        if dim == 2:
            out = torch.empty((B, M), device=dev, dtype=out_dtype)
            reduce_axis = 2
            grid = (triton.cdiv(M, BM),)
        elif dim == 1:
            out = torch.empty((B, N), device=dev, dtype=out_dtype)
            reduce_axis = 1
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        else:
            out = torch.empty((M, N), device=dev, dtype=out_dtype)
            reduce_axis = 0
            grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))

        _bmm_count_nonzero_kernel[grid](
            x, y, out, M, K, N,
            REDUCE_DIM=reduce_axis,
            BM=BM, BN=BN, BK=BK,
        )
        return out
