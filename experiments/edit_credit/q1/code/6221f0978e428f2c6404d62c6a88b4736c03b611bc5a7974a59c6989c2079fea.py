import torch
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < size
    tl.store(out_ptr + offs, offs.to(tl.float32), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        out = torch.empty(self.size, dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = ((self.size + BLOCK - 1) // BLOCK,)
        _arange_kernel[grid](out, self.size, BLOCK=BLOCK)
        return out
