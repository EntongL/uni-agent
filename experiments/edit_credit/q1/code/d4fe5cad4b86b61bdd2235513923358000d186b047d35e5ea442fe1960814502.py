import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_eq_kernel(x_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    c = tl.cos(x)
    res = (c == 1)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        numel = x.numel()
        BLOCK = 4096
        grid = (triton.cdiv(numel, BLOCK),)
        _cos_eq_kernel[grid](x, out, numel, BLOCK=BLOCK)
        return out
