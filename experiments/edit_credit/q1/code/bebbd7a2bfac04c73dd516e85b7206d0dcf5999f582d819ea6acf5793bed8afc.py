import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_fmod_kernel(X_ptr, BIAS_ptr, OUT_ptr,
                          M, N,
                          BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask)

    # PyTorch Softplus default: beta=1, threshold=20
    # if x > threshold: return x
    # else: log(1 + exp(x))  [stable: max(x,0) + log(1+exp(-|x|))]
    stable_sp = tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x)))
    sp = tl.where(x > 20.0, x, stable_sp)

    # load bias (shape N, broadcast over M)
    bias_ptrs = BIAS_ptr + offs_n
    bias = tl.load(bias_ptrs, mask=mask_n)

    # torch.fmod(x, y) = x - trunc(x / y) * y
    bias_b = bias[None, :]
    ratio = sp / bias_b
    # trunc toward zero
    trunc_ratio = tl.where(ratio >= 0, tl.floor(ratio), tl.ceil(ratio))
    result = sp - trunc_ratio * bias_b

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.softplus = nn.Softplus()
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.input_size = input_size
        self.bias_shape = bias_shape

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty_like(x)
        BM = 64
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _softplus_fmod_kernel[grid](x, self.bias, out, M, N,
                                    BM=BM, BN=BN)
        return out
