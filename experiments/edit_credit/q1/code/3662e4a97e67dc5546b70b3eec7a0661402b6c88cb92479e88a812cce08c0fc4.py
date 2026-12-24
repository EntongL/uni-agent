import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_kernel(X, Out, M, N, BLOCK_SIZE: tl.constexpr):
    r = tl.program_id(0)
    b = tl.program_id(1)
    offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    base = r * (2 * N)
    x1 = tl.load(X + base + offs)
    x2 = tl.load(X + base + N + offs)
    sig = tl.sigmoid(x2)
    out = sig * x1
    tl.store(Out + r * N + offs, out)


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
