import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu6_glu_kernel(x_ptr, out_ptr, rows, half, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_C)
    a = tl.load(x_ptr + pid * (2 * half) + cols)
    b = tl.load(x_ptr + pid * (2 * half) + half + cols)
    a = tl.minimum(tl.maximum(a, 0.0), 6.0)
    b = tl.minimum(tl.maximum(b, 0.0), 6.0)
    out = a * tl.sigmoid(b)
    tl.store(out_ptr + pid * half + cols, out)


class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        C = shape[-1]
        half = C // 2
        rows = 1
        for s in shape[:-1]:
            rows *= s
        out = torch.empty(shape[:-1] + (half,), dtype=x.dtype, device=x.device)
        _relu6_glu_kernel[(rows,)](x, out, rows, half, BLOCK_C=C)
        return out
