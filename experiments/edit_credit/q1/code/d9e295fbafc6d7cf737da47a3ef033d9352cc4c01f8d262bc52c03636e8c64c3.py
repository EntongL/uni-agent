import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(x_ptr, bias_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    x = tl.load(x_ptr + offsets, mask=mask)
    # softplus(x) = log(1 + exp(x)), numerically stable
    sp = tl.log1p(tl.exp(x))
    b = tl.load(bias_ptr)
    res = (sp == b)
    tl.store(out_ptr + offsets, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _softplus_eq_kernel[grid](x, self.bias, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
