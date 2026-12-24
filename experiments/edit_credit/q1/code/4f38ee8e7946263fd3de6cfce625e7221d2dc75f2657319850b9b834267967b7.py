import torch
import triton
import triton.language as tl


@triton.jit
def _sqrt_isinf_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.sqrt(x)
    # sqrt of any finite float32 is bounded well below 1e30; only inf exceeds it.
    result = y > 1e30
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(shape))

    def forward(self, x):
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _sqrt_isinf_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
