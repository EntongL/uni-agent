import torch
import triton
import triton.language as tl


@triton.jit
def _sin_bias_kernel(x_ptr, bias_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    vals = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.sin(vals) + tl.load(bias_ptr)
    tl.store(out_ptr + offs, s, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _sin_bias_kernel[grid](x, self.bias, out, numel, BLOCK=BLOCK)
        return out
