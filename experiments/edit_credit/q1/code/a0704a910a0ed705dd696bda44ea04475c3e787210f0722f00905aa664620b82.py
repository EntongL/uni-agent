import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _isinf_addcmul_kernel(x_ptr, tensor_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    isinf = tl.abs(x) == float('inf')
    isinf_f = isinf.to(x.dtype)
    t = tl.load(tensor_ptr + offs, mask=mask)
    result = t + isinf_f * isinf_f
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(shape))

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = (256,)
        _isinf_addcmul_kernel[grid](x, self.tensor, out, numel, BLOCK=BLOCK)
        return out
