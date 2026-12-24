import torch
import triton
import triton.language as tl


@triton.jit
def _bmm_cnz_kernel(
    X_ptr, Y_ptr, Out_ptr,
    M, K, N,
    count_dim: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """
    Exact batched GEMM followed by a count_nonzero along count_dim.

    x: (B, M, K), y: (B, K, N), product P[b, m, n] = sum_k x[b, m, k] * y[b, k, n]
    count_nonzero(P, dim=count_dim):
        dim=2 -> (B, M)   dim=1 -> (B, N)   dim=0 -> (M, N)

    P is formed elementwise over its (b, m, k, n) broadcast: the x-tile
    x[b, m, k] and the y-tile y[b, k, n] share only the k axis, so the full
    (b, m, k, n) product is a single elementwise multiply that reduces exactly
    over k.  No tl.dot, no min/tl.where clamp: masked lanes load 0.0, multiply to
    0.0, and compare 0.0 != 0.0 -> False, so they contribute exactly 0 to the
    nonzero count (a genuine zero of P is likewise counted False).
    """
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # acc[m, n] = sum_k x[b, m, k] * y[b, k, n]   (elementwise bmm, exact)
    acc = tl.zeros((BM, BN), dtype=X_ptr.dtype.element_ty)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x_ptrs = X_ptr + b * M * K + offs_m[:, None] * K + offs_k[None, :]
        x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        y_ptrs = Y_ptr + b * K * N + offs_k[:, None] * N + offs_n[None, :]
        y_tile = tl.load(y_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc += tl.sum(x_tile[:, :, None] * y_tile[None, :, :], axis=1)

    # Mask padded product lanes so they never register as nonzero.
    valid = mask_m[:, None] & mask_n[None, :]
    nz = (acc != 0.0).to(tl.float32)
    nz = tl.where(valid, nz, 0.0)

    if count_dim == 2:
        # Count along n (axis 1): result (B, M)
        counts = tl.sum(nz, axis=1)
        tl.store(Out_ptr + b * M + offs_m, counts.to(Out_ptr.dtype.element_ty),
                 mask=mask_m)
    elif count_dim == 1:
        # Count along m (axis 0): result (B, N); m_tiles add into the same slot
        partial = tl.sum(nz, axis=0)
        tl.atomic_add(Out_ptr + b * N + offs_n, partial.to(Out_ptr.dtype.element_ty),
                      mask=mask_n)
    else:
        # Count along b (axis 0 of the 3-D product): result (M, N); all batches
        # and m_tiles add into the same (m, n) slot.
        tl.atomic_add(Out_ptr + offs_m[:, None] * N + offs_n[None, :], nz,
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
        dev = x.device

        BM = triton.next_power_of_2(M)
        BN = triton.next_power_of_2(N)
        BK = triton.next_power_of_2(K)

        if count_dim == 2:
            out = torch.empty((B, M), device=dev, dtype=torch.int64)
        elif count_dim == 1:
            out = torch.zeros((B, N), device=dev, dtype=torch.int64)
        else:
            out = torch.zeros((M, N), device=dev, dtype=torch.int64)

        grid = (triton.cdiv(M, BM), B)
        _bmm_cnz_kernel[grid](
            x, y, out,
            M, K, N,
            count_dim=count_dim,
            BM=BM, BN=BN, BK=BK,
        )
        return out
