import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _max_einsum_kernel(X, Out, N, C, H, W, BLOCK_C: tl.constexpr):
    h = tl.program_id(0)
    w = tl.program_id(1)
    # reduce over c in [0, C): x[n, c, h, w] at n*C*H*W + c*H*W + h*W + w
    # max over c -> y[n, h, w]; einsum ijk->kj with i=n,j=h,k=w -> out[w, h] = y[n, h, w]
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    base = X + h * W + w
    vals = tl.load(base + c * H * W, mask=mask, other=float('-inf'))
    m = tl.max(vals, axis=0)
    tl.store(Out + w * H + h, m)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((W, H), dtype=x.dtype, device=x.device)
        BLOCK_C = triton.next_power_of_2(C)
        grid = (H, W)
        _max_einsum_kernel[grid](x, out, N, C, H, W, BLOCK_C=BLOCK_C)
        return out
