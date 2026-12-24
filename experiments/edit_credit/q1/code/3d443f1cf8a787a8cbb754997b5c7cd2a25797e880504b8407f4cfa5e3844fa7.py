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

    # Since K is small (reduction dim), load entire K at once if K <= BLOCK_K
    # Loop over K in tiles of BLOCK_K
    res = tl.full((BLOCK_M,), float('-inf'), dtype=X_ptr.dtype.element_ty)

    k_iter = 0
    while k_iter * BLOCK_K < K:
        offs_k = k_iter * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        mask2d = mask_m[:, None] & mask_k[None, :]

        x = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask2d, other=float('-inf'))
        x = tl.maximum(x, min_value)
        tile_max = tl.max(x, axis=1)
        res = tl.maximum(res, tile_max)
        k_iter = k_iter + 1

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
        # Use a fixed BLOCK_K that covers K; K is the reduction dimension
        BLOCK_K = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BLOCK_M),)
        _clamp_min_max_kernel[grid](
            x, out,
            M, K,
            self.min_value,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out
