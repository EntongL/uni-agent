import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    # x has shape (..., 2*C); first half is a, second half is b
    half = N // 2
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(x_ptr + half + offs, mask=mask, other=0.0)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    result = a * tl.sigmoid(b)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        half = N // 2
        out = torch.empty(half, device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = ((half + BLOCK - 1) // BLOCK,)
        _relu6_glu_kernel[grid](x, out, N, BLOCK=BLOCK)
        return out.reshape(x.shape[:-1] + (half // x.shape[-1],))
