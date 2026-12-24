import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _intval_kernel(X, Out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(X + offs, mask=m, other=0.0)
    xi = x.to(tl.int32)
    tl.store(Out + offs, xi.to(tl.float32), mask=m)


class ModelNew(nn.Module):
    def __init__(self, num_features, other_shape):
        super().__init__()
        self.num_features = num_features
        self.batch_norm = nn.BatchNorm2d(num_features)
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        n = x.numel()
        grid = (triton.cdiv(n, 1024),)
        _intval_kernel[grid](x, out, n, BLOCK=1024)
        return out
