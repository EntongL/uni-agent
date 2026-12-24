import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, half_n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < half_n
    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(x_ptr + half_n + offs, mask=mask)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        half_n = shape[-1] // 2
        out = torch.empty(shape[:-1] + (half_n,), device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK = 256
        grid = ((total + BLOCK - 1) // BLOCK,)
        _relu6_glu_kernel[grid](x, out, half_n, BLOCK=BLOCK)
        return out
