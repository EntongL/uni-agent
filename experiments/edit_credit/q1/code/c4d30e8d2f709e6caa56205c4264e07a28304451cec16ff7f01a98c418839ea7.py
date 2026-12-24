import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sigmoid_div_kernel(X, DIV, OUT,
                        M, K,
                        BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)

    mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)

    x = tl.load(X + offs_m[:, None] * K + offs_k[None, :], mask=mask)
    s = tl.sigmoid(x)
    d = tl.load(DIV + offs_m[:, None], mask=offs_m[:, None] < M)
    out = s / d[:, None]
    tl.store(OUT + offs_m[:, None] * K + offs_k[None, :], out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, divisor_shape):
        super().__init__()
        self.divisor = nn.Parameter(torch.randn(divisor_shape))

    def forward(self, x):
        B, C, H, W = x.shape
        x2 = x.contiguous()
        div = self.divisor.reshape(C)
        out = torch.empty_like(x2)
        x_flat = x2.view(B * C, H * W)
        div_flat = div.view(C)
        out_flat = out.view(B * C, H * W)

        M = B * C
        K = H * W
        BLOCK_M = 32
        BLOCK_K = 128
        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
        _sigmoid_div_kernel[grid](x_flat, div_flat, out_flat, M, K,
                                  BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
