import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    # Every program reduces the full flattened (x-y)^2 so all programs observe the
    # same total; program 0 stores sinc(sqrt(total)). No atomic needed.
    total = tl.zeros((), dtype=x_ptr.dtype.element_ty)
    base = tl.arange(0, BLOCK_SIZE)
    for start in range(0, n, BLOCK_SIZE):
        offs = start + base
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        y = tl.load(y_ptr + offs, mask=mask, other=0.0)
        d = x - y
        total += tl.sum(d * d)
    dist = tl.sqrt(total)
    if tl.program_id(0) == 0:
        PI = 3.14159265358979323846
        sinc = tl.sin(PI * dist) / (PI * dist)
        tl.store(out_ptr, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n = x.numel()
        dev = x.device
        dt = x.dtype
        out = torch.empty((), device=dev, dtype=dt)
        BLOCK_SIZE = 1024
        num_programs = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
        _dist_sinc_kernel[(num_programs,)](x, y, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
