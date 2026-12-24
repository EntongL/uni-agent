import torch
import triton
import triton.language as tl


@triton.jit
def _min_clone_kernel(x_ptr, out_ptr, min_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, vals, mask=mask)
    tl.store(min_ptr, tl.min(vals))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        min_val = torch.empty((), dtype=x.dtype, device=x.device)
        n = x.numel()
        BLOCK = 8192
        _min_clone_kernel[(1,)](x, out, min_val, n, BLOCK=BLOCK)
        return min_val, out
