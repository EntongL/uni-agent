import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    result = (tl.cos(x) == 1).to(Out.dtype.element_ty)
    tl.store(Out + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        block = 128
        grid = (triton.cdiv(n, block),)
        _cos_eq_kernel[grid](x, out, n, BLOCK=block)
        return out
