import torch
import triton
import triton.language as tl


@triton.jit
def _mean_multiply_kernel(X_ptr, OUT_ptr, multiplier,
                          M, K, L,
                          BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_L: tl.constexpr):
    # Each program handles a tile of the output of shape (BLOCK_M, 1, BLOCK_K, BLOCK_L)
    # Output shape: (M, 1, K, L)
    # Input shape: (M, 3, K, L)
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_l = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)

    # masks
    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_l = offs_l < L
    mask_3d = mask_m[:, None, None] & mask_k[None, :, None] & mask_l[None, None, :]

    # Accumulate sum over dim=1 (size 3)
    _acc = tl.zeros((BLOCK_M, BLOCK_K, BLOCK_L), dtype=X_ptr.dtype.element_ty)
    for d in tl.static_range(3):
        # input index: [m, d, k, l] -> flat: ((m * 3 + d) * K + k) * L + l
        x_ptrs = X_ptr + (offs_m[:, None, None] * 3 + d) * (K * L) + offs_k[None, :, None] * L + offs_l[None, None, :]
        x_vals = tl.load(x_ptrs, mask=mask_3d, other=0.0)
        _acc += x_vals

    _acc = _acc / 3.0
    _acc = _acc * multiplier

    # output index: [m, 0, k, l] -> flat: (m * 1 + 0) * (K * L) + k * L + l = m * K * L + k * L + l
    out_ptrs = OUT_ptr + offs_m[:, None, None] * (K * L) + offs_k[None, :, None] * L + offs_l[None, None, :]
    tl.store(out_ptrs, _acc, mask=mask_3d)


class ModelNew(torch.nn.Module):
    def __init__(self, multiplier):
        super(ModelNew, self).__init__()
        self.multiplier = multiplier

    def forward(self, x):
        # x shape: (M, 3, K, L) e.g. (10, 3, 5, 5)
        M, D, K, L = x.shape
        # output shape: (M, 1, K, L)
        out = torch.empty((M, 1, K, L), dtype=x.dtype, device=x.device)

        # Choose block sizes
        BLOCK_M = triton.next_power_of_2(M) if M <= 128 else 128
        BLOCK_K = triton.next_power_of_2(K) if K <= 128 else 128
        BLOCK_L = triton.next_power_of_2(L) if L <= 128 else 128

        # Grid: number of tiles
        grid_m = triton.cdiv(M, BLOCK_M)
        grid_k = triton.cdiv(K, BLOCK_K)
        grid_l = triton.cdiv(L, BLOCK_L)

        _mean_multiply_kernel[(grid_m, grid_k, grid_l)](
            x, out, self.multiplier,
            M, K, L,
            BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, BLOCK_L=BLOCK_L,
        )
        return out
