import torch
import triton
import triton.language as tl


@triton.jit
def _fused_hardsigmoid_hardtanh_logsumexp_kernel(X, OUT,
                                                  M, N,
                                                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # Pass 1: compute hardsigmoid+hardtanh, find row max
    row_max = tl.full((BLOCK_M,), float('-inf'), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        mask2d = mask_m[:, None] & mask_n[None, :]
        x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(x_ptrs, mask=mask2d, other=float('-inf'))
        # hardsigmoid: clamp(x/6 + 0.5, 0, 1)
        hs = x / 6.0 + 0.5
        hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)
        # hardtanh with min_val=1, max_val=6: clamp(hs, 1, 6)
        ht = tl.maximum(tl.minimum(hs, 6.0), 1.0)
        # mask out-of-bounds to -inf so they don't affect max
        ht = tl.where(mask2d, ht, float('-inf'))
        tile_max = tl.max(ht, axis=1)
        row_max = tl.maximum(row_max, tile_max)

    # Pass 2: recompute hardsigmoid+hardtanh, compute sum(exp(ht - row_max))
    row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n_start in range(0, N, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        mask2d = mask_m[:, None] & mask_n[None, :]
        x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
        x = tl.load(x_ptrs, mask=mask2d, other=float('-inf'))
        hs = x / 6.0 + 0.5
        hs = tl.maximum(tl.minimum(hs, 1.0), 0.0)
        ht = tl.maximum(tl.minimum(hs, 6.0), 1.0)
        ht = tl.where(mask2d, ht, float('-inf'))
        row_sum += tl.sum(tl.exp(ht - row_max[:, None]), axis=1)

    result = row_max + tl.log(row_sum)
    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, result, mask=mask_m)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.alpha = 1
        self.beta = 6
        self.M = size[0]
        self.N = size[1]

    def forward(self, x):
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty(M, device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M),)
        _fused_hardsigmoid_hardtanh_logsumexp_kernel[grid](x, out, M, N,
                                                            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
