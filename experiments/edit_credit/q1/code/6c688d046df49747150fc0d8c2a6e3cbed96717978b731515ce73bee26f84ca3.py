import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_gelu_kernel(X, Out, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X + row * N + cols, mask=mask, other=float('-inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    e = e / tl.sum(e, axis=0)
    # GELU (erf form)
    gelu = 0.5 * e * (1.0 + tl.math.erf(e * 0.7071067811865476))
    tl.store(Out + row * N + cols, gelu, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.shape[-1]
        rows = x.numel() // n
        BLOCK_N = triton.next_power_of_2(n)
        _softmax_gelu_kernel[(rows,)](x, out, n, BLOCK_N=BLOCK_N)
        return out
