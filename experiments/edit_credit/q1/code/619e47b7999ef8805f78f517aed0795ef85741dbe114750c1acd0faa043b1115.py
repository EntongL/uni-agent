import torch
import triton
import triton.language as tl


@triton.jit
def _batched_dist_sinc_kernel(x_ptr, y_ptr, out_ptr,
                              M, N,
                              BLOCK_SIZE: tl.constexpr):
    m = tl.program_id(0)
    if m >= M:
        return
    base = m * N
    xbase = x_ptr + base
    ybase = y_ptr + base
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for start in range(0, N, BLOCK_SIZE):
        c = start + offs
        mask = c < N
        xv = tl.load(xbase + c, mask=mask, other=0.0)
        yv = tl.load(ybase + c, mask=mask, other=0.0)
        d = xv - yv
        acc += d * d
    ss = tl.sum(acc)
    dist = tl.sqrt(ss)
    pi = tl.constexpr(3.14159265358979323846)
    arg = pi * dist
    val = tl.where(dist == 0.0, 1.0, tl.sin(arg) / arg)
    tl.store(out_ptr + m, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        if x.dim() == 2:
            M, N = x.shape
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
        else:
            M = x.shape[0]
            N = x.numel() // M
            out = torch.empty((M,) + x.shape[1:], device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 256
        _batched_dist_sinc_kernel[(M,)](x, y, out, M, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
