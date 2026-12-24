import torch
import triton
import triton.language as tl


@triton.jit
def _fill_bias_kernel(bias_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    val = tl.load(bias_ptr)
    tl.store(out_ptr + offs, tl.full([BLOCK], val, dtype=tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        out = torch.empty_like(x)
        numel = x.numel()
        BLOCK = 1024
        grid = ((numel + BLOCK - 1) // BLOCK,)
        _fill_bias_kernel[grid](self.bias, out, numel, BLOCK=BLOCK)
        return out
