import torch
import triton
import triton.language as tl


@triton.jit
def _arange_kernel(out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, offs, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        out = torch.empty(self.size, dtype=x.dtype, device=x.device)
        _arange_kernel[(1,)](out, self.size, BLOCK=triton.next_power_of_2(self.size))
        return out
