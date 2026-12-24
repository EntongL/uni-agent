import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _expm1_ge_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask)
    result = tl.exp(x) - 1.0
    y = result >= 0.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super(ModelNew, self).__init__()
        self.in_features = in_features

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(N, BLOCK),)
        _expm1_ge_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out
