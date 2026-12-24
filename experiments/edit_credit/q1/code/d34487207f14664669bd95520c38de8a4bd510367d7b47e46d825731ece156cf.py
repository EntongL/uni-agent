import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, N, C, H, W, BLOCK_H: tl.constexpr):
    w = tl.program_id(0)
    c = tl.program_id(1)
    # out[w, c] = max over (n, h) of x[n, c, h, w]
    # x[n, c, h, w] at n*C*H*W + c*H*W + h*W + w
    h = tl.arange(0, BLOCK_H)
    mask = h < H
    # gather over n and h
    m = float('-inf')
    for n in range(0, N):
        vals = tl.load(X + n * C * H * W + c * H * W + h * W + w,
                       mask=mask, other=float('-inf'))
        m = tl.maximum(m, tl.max(vals, axis=0))
    tl.store(Out + w * C + c, m)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((W, C), dtype=x.dtype, device=x.device)
        BLOCK_H = triton.next_power_of_2(H)
        grid = (W, C)
        _max_einsum_kernel[grid](x, out, N, C, H, W, BLOCK_H=BLOCK_H)
        return out
