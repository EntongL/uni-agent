import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_eq_kernel(x_ptr, bias_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(bias_ptr)
    # Softplus default: beta=1, threshold=20
    # sp = x if x > 20 else log(1 + exp(x))
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
    eq = (sp == b).to(tl.int8)
    tl.store(out_ptr + offs, eq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n, BLOCK_SIZE),)
        _softplus_eq_kernel[grid](x, self.bias, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
