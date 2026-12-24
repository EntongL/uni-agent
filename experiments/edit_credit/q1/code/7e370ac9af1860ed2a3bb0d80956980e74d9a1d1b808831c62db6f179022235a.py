import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnz_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    count_dim: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """
    Compute C = bmm(x, y) where x: (B,M,K), y: (B,K,N), C: (B,M,N).
    Then count_nonzero along count_dim.
    Each program handles a (b, m_tile) block.
    """
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # Manual matmul: acc[m, n] = sum_k x[b, m, k] * y[b, k, n]
    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        # Load x[b, m, k] tile: shape (BM, BK)
        x_ptrs = x_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :]
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        # Load y[b, k, n] tile: shape (BK, BN)
        y_ptrs = y_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :]
        y_tile = tl.load(y_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        # Outer product accumulate: (BM, BK) x (BK, BN) -> (BM, BN)
        acc += tl.sum(x_tile[:, :, None] * y_tile[None, :, :], axis=1)

    # Mask out padded positions
    valid = mask_m[:, None] & mask_n[None, :]
    acc = tl.where(valid, acc, 0.0)

    nonzero = (acc != 0).to(tl.int64)

    if count_dim == 2:
        # Count along N (axis 1): result shape (B, M)
        counts = tl.sum(nonzero, axis=1)  # (BM,)
        tl.store(out_ptr + b * M + offs_m, counts, mask=mask_m)
    elif count_dim == 1:
        # Count along M (axis 0): result shape (B, N), atomic since multiple m_tiles
        partial = tl.sum(nonzero, axis=0)  # (BN,)
        tl.atomic_add(out_ptr + b * N + offs_n, partial, mask=mask_n)
    else:
        # Count along B: result shape (M, N), atomic
        tl.atomic_add(out_ptr + offs_m[:, None] * N + offs_n[None, :], nonzero,
                      mask=mask_m[:, None] & mask_n[None, :])


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape, dim):
        super().__init__()
        self.tensor_shape = tensor_shape
        self.dim = dim

    def forward(self, x, y):
        B, M, K = x.shape
        _, K2, N = y.shape
        count_dim = self.dim

        BM = max(2, triton.next_power_of_2(M))
        BN = max(2, triton.next_power_of_2(N))
        BK = max(2, triton.next_power_of_2(K))

        if count_dim == 2:
            out = torch.empty((B, M), device=x.device, dtype=torch.int64)
        elif count_dim == 1:
            out = torch.zeros((B, N), device=x.device, dtype=torch.int64)
        else:
            out = torch.zeros((M, N), device=x.device, dtype=torch.int64)

        grid = (triton.cdiv(M, BM), B)
        _bmm_cnz_kernel[grid](
            x, y, out,
            B, M, K, N,
            count_dim=count_dim,
            BM=BM, BN=BN, BK=BK,
        )
        return out
