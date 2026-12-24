import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_max_kernel(X, OUT,
                          min_val,
                          M, K,
                          BLOCK_M: tl.constexpr,
                          BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_k = offs_k < K
    mask_2d = mask_m[:, None] & mask_k[None, :]
    x = tl.load(X + offs_m[:, None] * K + offs_k[None, :], mask=mask_2d, other=float('-inf'))
    x = tl.maximum(x, min_val)
    res = tl.max(x, axis=1)
    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, res, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size, min_value):
        super().__init__()
        self.input_size = input_size
        self.min_value = min_value

    def forward(self, x):
        M, K = x.shape
        OUT = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_M = 16
        BLOCK_K = triton.next_power_of_2(K)
        grid = (triton.cdiv(M, BLOCK_M),)
        _clamp_min_max_kernel[grid](
            x, OUT,
            self.min_value,
            M, K,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
        )
        return OUT
