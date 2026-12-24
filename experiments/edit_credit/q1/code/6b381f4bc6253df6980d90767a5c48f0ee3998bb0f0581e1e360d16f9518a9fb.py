import torch
import triton
import triton.language as tl


@triton.jit
def _exp_sinc_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    e = tl.exp(x)
    # torch.sinc(x) = sin(pi * x) / (pi * x), with sinc(0) = 1
    arg = tl.math.pi * e
    result = tl.where(arg == 0, 1.0, tl.sin(arg) / arg)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 128
        grid = (triton.cdiv(n_elements, BLOCK),)
        _exp_sinc_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
