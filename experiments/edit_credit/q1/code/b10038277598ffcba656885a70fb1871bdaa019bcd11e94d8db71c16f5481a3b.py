import torch
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, offs.to(out_ptr.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        out = torch.empty(x.shape[0] if x.dim() else self.size, dtype=x.dtype, device=x.device)
        n = self.size
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)
        _arange_kernel[grid](out, n, BLOCK=BLOCK)
        return out
