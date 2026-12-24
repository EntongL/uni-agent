import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_full_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.exp(v) - 1.0, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.data_ptr() // x.element_size()
        out = torch.empty((n,), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(n, 256),)
        _expm1_full_kernel[grid](x, out, n, BLOCK=256)
        return out
