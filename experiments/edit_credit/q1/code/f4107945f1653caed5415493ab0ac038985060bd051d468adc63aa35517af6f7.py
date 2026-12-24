import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_tan_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    y = tl.load(y_ptr + offs, mask=mask, other=0)
    result = tl.where((x != 0) | (y != 0), 1.0, 0.0)
    out = tl.math.sin(result) / tl.math.cos(result)
    tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out = torch.empty_like(x, dtype=torch.float32)
        n = x.numel()
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _logical_or_tan_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        return out
