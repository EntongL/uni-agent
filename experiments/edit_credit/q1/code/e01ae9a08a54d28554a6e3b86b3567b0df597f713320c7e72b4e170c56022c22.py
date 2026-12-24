import torch
import triton
import triton.language as tl


@triton.jit
def _eq_log10_kernel(x_ptr, y_ptr, out_ptr, n_elements, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    equal_mask = tl.where(x == y, 1.0, 0.0)
    result = tl.log(equal_mask + eps) / 2.302585092994046
    tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        BLOCK = 1024
        grid = (triton.cdiv(n_elements, BLOCK),)
        _eq_log10_kernel[grid](x, y, out, n_elements, self.eps, BLOCK=BLOCK)
        return out
