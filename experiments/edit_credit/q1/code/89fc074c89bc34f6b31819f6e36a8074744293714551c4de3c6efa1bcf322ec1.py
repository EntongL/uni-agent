import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X_ptr, OUT_ptr,
                          M, K,
                          min_val,
                          BLOCK_M: tl.constexpr,
                          BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_2d = mask_m[:, None] & mask_k[None, :]
    x = tl.load(X_ptr + offs_m[:, None] * K + offs_k[None, :], mask=mask_2d, other=float('-inf'))
    x = tl.maximum(x, min_val)
    res = tl.max(x, axis=1)
    out_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.store(OUT_ptr + out_offs, res, mask=out_offs < M)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        M, K = x.shape
        BLOCK_M = triton.next_power_of_2(M)
        BLOCK_K = triton.next_power_of_2(K)
        out = torch.empty((M,), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(M, BLOCK_M),)
        _clamp_min_max_kernel[grid](
            x, out,
            M, K,
            self.min_value,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return out
