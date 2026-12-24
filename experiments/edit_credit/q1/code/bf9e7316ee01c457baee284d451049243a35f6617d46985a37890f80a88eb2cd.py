import torch
import triton
import triton.language as tl


@triton.jit
def _digamma_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    x = tl.abs(x)
    # digamma via Lanczos approximation
    result = tl.where(x < 1.0, tl.log(x) - 1.0 / x, x * 0.0)
    # series: psi(x) = sum_{k=0}^{inf} (1/(k+1) - 1/(k+x))
    for k in range(0, 100):
        result += 1.0 / (k + 1.0) - 1.0 / (k + x)
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _digamma_kernel[grid](x, out, n_elements, BLOCK=BLOCK)
        return out
