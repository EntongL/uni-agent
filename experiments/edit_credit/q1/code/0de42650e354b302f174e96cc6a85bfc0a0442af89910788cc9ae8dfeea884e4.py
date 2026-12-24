import torch
import triton
import triton.language as tl


@triton.jit
def _add_nansum_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    a = tl.load(x_ptr + offs, mask=mask)
    b = tl.load(y_ptr + offs, mask=mask)
    s = a + b
    # nansum semantics: replace NaNs with 0.0 before summing (NaN != NaN)
    s = tl.where(s != s, 0.0, s)
    r = tl.sum(s, 0)
    tl.store(out_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self, scalar):
        super().__init__()
        self.scalar = scalar

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        dev = x.device
        out = torch.empty((), dtype=x.dtype, device=dev)
        BLOCK_SIZE = triton.next_power_of_2(max(1, numel))
        grid = (1,)
        _add_nansum_kernel[grid](x, y, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
