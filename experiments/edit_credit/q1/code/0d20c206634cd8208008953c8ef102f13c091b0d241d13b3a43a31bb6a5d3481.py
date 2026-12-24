import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnz_dim2_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """count_nonzero along dim=2 (N axis). out shape (B, M)."""
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(x_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        y_tile = tl.load(y_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :],
                         mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(x_tile, y_tile, acc)

    nonzero = (acc != 0).to(tl.int64)
    counts = tl.sum(nonzero, axis=1)
    tl.store(out_ptr + b * M + offs_m, counts, mask=mask_m)


@triton.jit
def _bmm_cnz_dim1_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """count_nonzero along dim=1 (M axis). out shape (B, N)."""
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(x_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        y_tile = tl.load(y_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :],
                         mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(x_tile, y_tile, acc)

    nonzero = (acc != 0).to(tl.int64)
    partial = tl.sum(nonzero, axis=0)
    tl.atomic_add(out_ptr + b * N + offs_n, partial, mask=mask_n)


@triton.jit
def _bmm_cnz_dim0_kernel(
    x_ptr, y_ptr, out_ptr,
    B, M, K, N,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """count_nonzero along dim=0 (B axis). out shape (M, N)."""
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=x_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(x_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :],
                         mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        y_tile = tl.load(y_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :],
                         mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(x_tile, y_tile, acc)

    nonzero = (acc != 0).to(tl.int64)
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

        # tl.dot requires min 16x16x16
        BM = max(16, triton.next_power_of_2(M))
        BN = max(16, triton.next_power_of_2(N))
        BK = max(16, triton.next_power_of_2(K))

        if count_dim == 2:
            out = torch.empty((B, M), device=x.device, dtype=torch.int64)
            grid = (triton.cdiv(M, BM), B)
            _bmm_cnz_dim2_kernel[grid](x, y, out, B, M, K, N,
                                       BM=BM, BN=BN, BK=BK)
        elif count_dim == 1:
            out = torch.zeros((B, N), device=x.device, dtype=torch.int64)
            grid = (triton.cdiv(M, BM), B)
            _bmm_cnz_dim1_kernel[grid](x, y, out, B, M, K, N,
                                       BM=BM, BN=BN, BK=BK)
        else:
            out = torch.zeros((M, N), device=x.device, dtype=torch.int64)
            grid = (triton.cdiv(M, BM), B)
            _bmm_cnz_dim0_kernel[grid](x, y, out, B, M, K, N,
                                       BM=BM, BN=BN, BK=BK)
        return out
