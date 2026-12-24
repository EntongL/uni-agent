import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_exp_kernel(X, W, Out, C, H, Wd, total, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0)
    num_programs = tl.num_programs(0)
    base = start * BLOCK_SIZE
    # strided tiling: program p handles blocks p, p+num_programs, ...
    for i in tl.range(base, total, num_programs * BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < total
        # destructure contiguous (N, C, H, W) flat index -> feature c
        w_ = offs % Wd
        rem = offs // Wd
        h_ = rem % H
        rem2 = rem // H
        c_ = rem2 % C
        x = tl.load(X + offs, mask=mask)
        xe = tl.exp(x)
        a = tl.load(W + c_, mask=mask)
        out = xe * tl.maximum(a, 0.0) + a * tl.minimum(xe, 0.0)
        tl.store(Out + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty_like(x)
        shape = x.shape
        # expect (N, C, H, W); feature dim is dim1 == in_features
        C = self.in_features
        Wd = shape[-1]
        H = shape[-2]
        total = x.numel()
        BLOCK_SIZE = 256
        GRID = 256
        _prelu_exp_kernel[(GRID,)](
            x, self.prelu.weight, out, C, H, Wd, total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
