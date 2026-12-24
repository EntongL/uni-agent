import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_add_bias_kernel(x_ptr, bias_ptr, out_ptr, numel, hw, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask)
    # x is (N, 1, H, W); bias is (1, H, W). bias index = offs % (H*W)
    b = tl.load(bias_ptr + (offs % hw), mask=mask)
    result = tl.cos(x) + b
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, bias_shape):
        super().__init__()
        self.bias = nn.ParameterList([nn.Parameter(torch.randn(bias_shape))])

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        hw = self.bias[0].shape[-1] * self.bias[0].shape[-2]
        BLOCK = 1024
        grid = (triton.cdiv(numel, BLOCK),)
        _cos_add_bias_kernel[grid](
            x, self.bias[0], out, numel, hw, BLOCK=BLOCK,
        )
        return out
