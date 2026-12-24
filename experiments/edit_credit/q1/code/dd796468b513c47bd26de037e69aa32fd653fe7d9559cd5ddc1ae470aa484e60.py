import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll12_kernel(X, Out,
                   N, C, H, W,
                   es1, es2,
                   BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    ar = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    offs = (pid.to(tl.int64) * BLOCK_SIZE + ar)

    Wf = tl.full((1,), W, tl.int64)
    Hf = tl.full((1,), H, tl.int64)
    Cf = tl.full((1,), C, tl.int64)
    e1 = tl.full((1,), es1, tl.int64)
    e2 = tl.full((1,), es2, tl.int64)

    total = N * C * H * W
    mask = offs < total

    w = offs % Wf
    t1 = offs // Wf
    h = t1 % Hf
    t2 = t1 // Hf
    c = t2 % Cf
    n = t2 // Cf

    src_c = (c - e1 + Cf) % Cf
    src_h = (h - e2 + Hf) % Hf

    src = ((n * Cf + src_c) * Hf + src_h) * Wf + w

    xval = tl.load(X + src, mask=mask)
    tl.store(Out + offs, xval, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_modules, shift):
        super().__init__()
        self.module_dict = nn.ModuleDict(input_modules)
        self.shift = shift

    def forward(self, x):
        Nmod = len(self.module_dict)
        N, C, H, W = x.shape
        s1 = (self.shift[0] * Nmod)
        s2 = (self.shift[1] * Nmod)
        es1 = s1 % C
        es2 = s2 % H
        out = torch.empty_like(x)
        total = N * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll12_kernel[(grid,)](x, out, N, C, H, W, es1, es2, BLOCK_SIZE=BLOCK_SIZE)
        return out
