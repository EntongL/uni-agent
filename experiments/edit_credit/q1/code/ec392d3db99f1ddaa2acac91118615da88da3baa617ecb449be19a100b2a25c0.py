import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_repeat_kernel(X, Out, M, K, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    # Each program handles one source row m of X.
    # relu(x[m]) is written to both out[2m] and out[2m+1].
    pid_m = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_k = offs_k < K
    mask_m = offs_m < M
    mask = mask_m[:, None] & mask_k[None, :]
    base = offs_m[:, None] * K + offs_k[None, :]
    val = tl.load(X + base, mask=mask, other=0.0)
    val = tl.maximum(val, 0.0)
    out_base = (2 * offs_m)[:, None] * K + offs_k[None, :]
    tl.store(Out + out_base, val, mask=mask)
    tl.store(Out + out_base + K, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x):
        M, K = x.shape
        out = torch.empty((2 * M, K), device=x.device, dtype=x.dtype)
        BLOCK_K = triton.next_power_of_2(K)
        BLOCK_M = 1
        grid = (M,)
        _relu_repeat_kernel[grid](x, out, M, K, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
