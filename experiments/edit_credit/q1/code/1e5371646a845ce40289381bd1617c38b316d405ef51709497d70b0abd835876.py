import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    half = N // 2
    # first half (a) and second half (b); GLU = a * sigmoid(b)
    a_ptr = X + offs_m[:, None] * N + offs_n[None, :]
    b_ptr = X + offs_m[:, None] * N + (half + offs_n)[None, :]
    a = tl.load(a_ptr)
    b = tl.load(b_ptr)
    out = a * tl.sigmoid(b)
    o_ptr = Out + offs_m[:, None] * half + offs_n[None, :]
    tl.store(o_ptr, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.half = in_features // 2

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        half = N // 2
        out = torch.empty((M, half), dtype=x.dtype, device=x.device)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(half, BLOCK_N))
        _glu_kernel[grid](x, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
