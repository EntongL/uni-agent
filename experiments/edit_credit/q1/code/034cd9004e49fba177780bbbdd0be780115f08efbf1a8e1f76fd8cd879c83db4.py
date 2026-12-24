import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1)
    offs_n = col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x2 = tl.load(X + row * (2 * N) + offs_n)
    x1 = tl.load(X + row * (2 * N) + offs_n + N)
    sig = tl.sigmoid(x1)
    out = sig * x2
    tl.store(Out + row * N + offs_n, out)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias_shape = bias_shape
        self.half = in_features // 2

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = self.half
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        BLOCK_SIZE = 64
        grid = (M, triton.cdiv(N, BLOCK_SIZE))
        _glu_kernel[grid](x, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
