import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(Xp, Op, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    x = tl.load(Xp + offs, mask=mask, other=0.0)
    y = tl.where((x > 0) | (x < 1), 1.0, 0.0)
    tl.store(Op + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        M, K = x.shape

        y = torch.empty_like(x)
        n_elem = M * K
        BLOCK = 1024
        grid = (triton.cdiv(n_elem, BLOCK),)
        _logical_or_kernel[grid](x, y, n_elem, BLOCK=BLOCK)

        out = F.linear(y, self.linear.weight, self.linear.bias)
        out = out + self.bias
        return out
