import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_softmax_kernel(X, Out,
                           stride_xm, stride_xn,
                           clamp_val,
                           N,
                           BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X + row * stride_xm + offs, mask=mask, other=float('-inf'))
    x = tl.minimum(tl.maximum(x, -clamp_val), clamp_val)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = tl.sum(e, axis=0)
    out = e / s
    tl.store(Out + row * stride_xm + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clamp_val, softmax_dim):
        super().__init__()
        self.clamp_val = clamp_val
        self.softmax_dim = softmax_dim

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        rows, cols = x.shape
        BLOCK_N = triton.next_power_of_2(cols)
        _clamp_softmax_kernel[(rows,)](
            x, out,
            x.stride(0), x.stride(1),
            self.clamp_val,
            cols,
            BLOCK_N=BLOCK_N,
        )
        return out
