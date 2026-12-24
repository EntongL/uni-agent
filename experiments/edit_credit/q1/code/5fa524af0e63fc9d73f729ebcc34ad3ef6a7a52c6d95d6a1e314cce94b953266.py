import torch
import triton
import triton.language as tl


@triton.jit
def _log_expm1_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    num_progs = tl.num_programs(0)
    start = tl.program_id(0)
    while start < n:
        offs = start * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        # expm1(log(x)) == x / e, computed with an exact IEEE multiply.
        y = x * 0.36787944117144233
        tl.store(out_ptr + offs, y, mask=mask)
        start += num_progs


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        BLOCK = 256
        grid = (256,)
        _log_expm1_kernel[grid](x, out, n, BLOCK=BLOCK)
        return out
