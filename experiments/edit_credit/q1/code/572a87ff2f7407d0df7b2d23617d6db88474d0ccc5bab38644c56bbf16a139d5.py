import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X_ptr, OUT_ptr,
                          M, K,
                          min_value,
                          BLOCK_M: tl.constexpr,
                          BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # Accumulator for max reduction over K
    res = tl.full((BLOCK_M,), float('-inf'), dtype=X_ptr.dtype.element_ty)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        mask2d = mask_m[:, None] & mask_k[None, :]

        # Load tile: shape (BLOCK_M, BLOCK_K)
        x = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask2d, other=float('-inf'))

        # clamp_min: elementwise max with min_value
        x = tl.maximum(x, min_value)

        # Reduce max along K dimension (axis=1)
        tile_max = tl.max(x, axis=1)  # shape (BLOCK_M,)
        res = tl.maximum(res, tile_max)

    tl.store(OUT_ptr + offs_m, res, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        M, K = x.shape
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_K = min(triton.next_power_of_2(K), 1024)
        grid = (triton.cdiv(M, BLOCK_M),)
        _clamp_min_max_kernel[grid](
            x, out,
            M, K,
            self.min_value,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out
