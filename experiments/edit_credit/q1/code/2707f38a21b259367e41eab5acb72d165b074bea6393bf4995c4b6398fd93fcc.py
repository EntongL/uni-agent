import torch
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, offs.to(tl.float32), mask=offs < n)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        out = torch.empty((self.size,), dtype=x.dtype, device=x.device)
        n = self.size
        BLOCK = 128
        grid = ((n + BLOCK - 1) // BLOCK,)
        _arange_kernel[grid](out, n, BLOCK=BLOCK)
        return out
