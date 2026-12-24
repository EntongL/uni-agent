import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_dist_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    base = pid * BLOCK_SIZE
    part = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)
    for start in range(base, N, npg * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(X + offs, mask=mask, other=0.0)
        y = tl.load(Y + offs, mask=mask, other=0.0)
        d = x - y
        part += d * d
    total = tl.sum(part, axis=0)
    dist = tl.sqrt(total)
    pi = 3.141592653589793
    arg = pi * dist
    tl.store(OUT, tl.sin(arg) / arg)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        dev = x.device
        out_dtype = torch.float64 if (x.dtype == torch.float64 or y.dtype == torch.float64) else torch.float32
        out = torch.empty((), dtype=out_dtype, device=dev)

        BLOCK_SIZE = 1024
        _sinc_dist_kernel[(256,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=4)

        return out
