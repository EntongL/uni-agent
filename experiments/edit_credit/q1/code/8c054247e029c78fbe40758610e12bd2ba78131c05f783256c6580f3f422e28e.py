import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _complex_exp_tanh_kernel(X, Y, n_pairs, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_pairs
    base = 2 * offs
    re = tl.load(X + base, mask=mask)
    im = tl.load(X + base + 1, mask=mask)

    c = tl.exp(re)
    ere = c * tl.cos(im)
    eim = c * tl.sin(im)

    a = ere * ere
    b = eim * eim
    den = a + b + 1.0
    tre = (a - b) / den
    tim = 2.0 * ere * eim / den

    tl.store(Y + base, tre, mask=mask)
    tl.store(Y + base + 1, tim, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        y = torch.empty_like(x)
        n_pairs = x.numel() // 2
        BLOCK_SIZE = 128
        grid = (triton.cdiv(n_pairs, BLOCK_SIZE),)
        _complex_exp_tanh_kernel[grid](x, y, n_pairs, BLOCK_SIZE=BLOCK_SIZE)
        return y
