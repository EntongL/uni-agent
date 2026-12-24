import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, r_ptr, N, PI, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    a = tl.load(x_ptr + offs, mask=mask, other=0.0)
    b = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = a - b
    s = tl.sum(d * d)
    dist = tl.sqrt(s)
    t = dist * PI
    sinc = tl.sin(t) / t
    tl.store(r_ptr + pid, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x2 = x.reshape(-1)
        y2 = y.reshape(-1)
        N = x2.numel()
        BLOCK_SIZE = 1024
        nblocks = triton.cdiv(N, BLOCK_SIZE)
        r = torch.empty((nblocks,), dtype=x.dtype, device=x.device)
        PI = 3.14159265358979323846264338327950288419716939937510582097494459
        _dist_sinc_kernel[(nblocks,)](x2, y2, r, N, PI, BLOCK_SIZE=BLOCK_SIZE)
        return r
