import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_sinc_kernel(x_ptr, out_ptr, n_elements, min_val, max_val, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, min_val), max_val)
    # torch.sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1
    y = tl.sin(tl.constexpr(3.141592653589793) * x) / (tl.constexpr(3.141592653589793) * x)
    y = tl.where(x == 0, 1.0, y)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _clamp_sinc_kernel[grid](x, out, n_elements, self.min_val, self.max_val, BLOCK=BLOCK)
        return out
