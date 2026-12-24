import torch
import triton
import triton.language as tl


@triton.jit
def _expm1_diag_kernel_v2(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.exp(x) - 1.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n = x.numel()
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _expm1_diag_kernel_v2[grid](x, out, n, BLOCK=BLOCK)
        return out
