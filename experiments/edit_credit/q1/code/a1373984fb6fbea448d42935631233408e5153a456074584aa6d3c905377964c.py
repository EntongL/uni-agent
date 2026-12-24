import torch
import triton
import triton.language as tl


@triton.jit
def _dist_reduce_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = a - b
    tl.store(out_ptr + pid, tl.sum(d * d))


@triton.jit
def _sinc_finalize_kernel(p_ptr, r_ptr, nblocks, PI):
    acc = 0.0
    for s in range(0, nblocks):
        acc += tl.load(p_ptr + s)
    dist = tl.sqrt(acc)
    t = dist * PI
    st = tl.sin(t)
    sinc = tl.where(tl.abs(t) < 1e-30, 1.0, st / t)
    tl.store(r_ptr, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x2 = x.reshape(-1)
        y2 = y.reshape(-1)
        N = x2.numel()

        BLOCK_SIZE = 1024
        nblocks = triton.cdiv(N, BLOCK_SIZE)

        partial = torch.empty((nblocks,), dtype=torch.float32, device=x.device)
        r = torch.empty((), dtype=torch.float32, device=x.device)

        _dist_reduce_kernel[(nblocks,)](x2, y2, partial, N, BLOCK_SIZE=BLOCK_SIZE)

        PI = 3.14159265358979323846264338327950288419716939937510582097494459
        _sinc_finalize_kernel[(1,)](partial, r, nblocks, PI)

        return r
