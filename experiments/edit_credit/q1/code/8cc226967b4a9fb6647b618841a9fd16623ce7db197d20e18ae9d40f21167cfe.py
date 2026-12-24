import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_cos_kernel(X, Out, K, BLOCK_SIZE: tl.constexpr):
    # x is (R, K); normalize over the K (dim=1) axis, then apply cos.
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < K
    ptr = X + row * K + cols
    x = tl.load(ptr, mask=mask, other=float("-inf")).to(tl.float32)
    xmax = tl.max(x, axis=0)
    e = tl.exp(x - xmax)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    # cos(a) = sin(a + pi/2); use tl.sin to avoid the tl.cos hardware path.
    res = tl.sin(sm + 1.5707963267948966)
    tl.store(Out + row * K + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        K = x.shape[self.dim]
        rows = x.numel() // K
        BLOCK_SIZE = triton.next_power_of_2(K)
        _softmax_cos_kernel[(rows,)](x, out, K, BLOCK_SIZE=BLOCK_SIZE)
        return out
