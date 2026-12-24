import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _exp_prelu_kernel(X, W, Out, total, HW, N, C, BLOCK_SIZE: tl.constexpr):
    start = tl.program_id(0)
    num_programs = tl.num_programs(0)
    base = start * BLOCK_SIZE
    for i in tl.range(base, total, num_programs * BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        m = offs < total
        # x is contiguous NCHW; channel index c for linear offset offs.
        c = (offs // HW) % C
        a = tl.load(W + c, mask=m)
        x = tl.load(X + offs, mask=m)
        y = tl.exp(x)
        out = tl.where(y >= 0, y, a * y)
        tl.store(Out + offs, out, mask=m)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.prelu = nn.PReLU(in_features)
        self.in_features = in_features

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        HW = H * W
        total = x.numel()
        out = torch.empty_like(x)
        _exp_prelu_kernel[(256,)](x, self.prelu.weight, out, total, HW, N, C,
                                  BLOCK_SIZE=256)
        return out
