import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_fmod_bias_kernel(
    x_ptr, bias_ptr, out_ptr,
    total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    r = x - b
    q = tl.floor(r / 2.0)
    res = r - q * 2.0
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_features, bias_shape):
        super().__init__()
        self.glu = nn.GLU(dim=1)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Reference: r = fmod(glu(x) - bias, 2.0);  out = r + bias
        r = torch.fmod(self.glu(x) - self.bias, 2.0)
        out = torch.empty_like(r)
        total = r.numel()
        BLOCK = 1024
        grid = (triton.cdiv(total, BLOCK),)
        _glu_fmod_bias_kernel[grid](r, self.bias, out, total, BLOCK=BLOCK)
        return out
