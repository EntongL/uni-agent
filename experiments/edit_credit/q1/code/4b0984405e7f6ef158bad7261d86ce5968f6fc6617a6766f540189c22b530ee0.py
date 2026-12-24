import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_sinc_kernel(
    x_ptr, out_ptr, n_elements,
    min_val, max_val,
    PI: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.minimum(tl.maximum(x, min_val), max_val)
    arg = PI * x
    # sinc(x) = sin(pi*x)/(pi*x); x==0 -> 1
    result = tl.where(arg == 0, 1.0, tl.sin(arg) / arg)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, min_val, max_val):
        super().__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n, BLOCK),)
        _clamp_sinc_kernel[grid](x, out, n, self.min_val, self.max_val, PI=3.141592653589793, BLOCK=BLOCK)
        return out
