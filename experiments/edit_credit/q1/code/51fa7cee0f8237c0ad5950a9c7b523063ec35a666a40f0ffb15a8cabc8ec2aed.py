import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _diag_kernel(X, W, LB, Y, N,
                 BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=X.dtype.element_ty)
    for k in tl.range(0, N, BLOCK_C):
        offs_k = k + tl.arange(0, BLOCK_C)
        tile_x = tl.load(X + offs_r[:, None] * N + offs_k[None, :])
        sig = tl.sigmoid(tile_x)
        tile_w = tl.load(W + offs_c[None, :] * N + offs_k[:, None])
        acc += tl.sum(sig[:, :, None] * tile_w[None, :, :], axis=1)
    tl.store(Y + offs_r[:, None] * N + offs_c[None, :], acc)


class ModelNew(nn.Module):
    def __init__(self, input_size, bias_shape):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.linear = nn.Linear(input_size, input_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        N = self.linear.in_features
        M = x.shape[0]
        Y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        R, C = 64, 32
        grid = (triton.cdiv(N, C), triton.cdiv(M, R))
        _diag_kernel[grid](x, self.linear.weight, self.linear.bias, Y, N,
                           BLOCK_R=R, BLOCK_C=C)
        return Y
