import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_bias_kernel(
    x_ptr, b_ptr, out_ptr,
    M, N,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs = offs_m[:, None] * N + offs_n[None, :]
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N
    mask = mask_m & mask_n

    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs_n, mask=mask_n).to(x.dtype)
    y = x + b[:, None]
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.gelu = nn.GELU()
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.linear(x)
        x = self.gelu(x)
        M, N = x.shape
        x = x.contiguous()
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BM = 32
        BN = 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _add_bias_kernel[grid](x, self.bias, out, M, N, BM=BM, BN=BN)
        return out
