import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_fmod_kernel(
    X_ptr,
    BIAS_ptr,
    OUT_ptr,
    M,  # batch_size (rows)
    N,  # input_size (cols)
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask)

    # softplus(x) = log(1 + exp(x))
    sp = tl.log(1.0 + tl.exp(x))

    # load bias (shape N, broadcast over M)
    bias_ptrs = BIAS_ptr + offs_n
    bias = tl.load(bias_ptrs, mask=mask_n)
    bias = bias[None, :]

    # fmod(sp, bias) = sp - trunc(sp / bias) * bias  (C fmod uses truncation toward zero)
    ratio = sp / bias
    # trunc toward zero: floor for positive, ceil for negative
    trc = tl.where(ratio >= 0.0, tl.floor(ratio), tl.ceil(ratio))
    result = sp - trc * bias

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.input_size = input_size
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_M = 128
        BLOCK_N = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _softplus_fmod_kernel[grid](x, self.bias, out, M, N, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return out
