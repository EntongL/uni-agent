import torch
import triton
import triton.language as tl


@triton.jit
def _partial_sum_kernel(X, Y, PART, n_elem, BLOCK_SIZE: tl.constexpr):
    # Fixed grid of 256 programs; each loops its strided tiles via tl.num_programs(0).
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    s = tl.zeros((), dtype=tl.float32)
    for start in tl.range(pid * BLOCK_SIZE, n_elem, num_prog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        xv = tl.load(X + offs, mask=mask, other=0.0)
        yv = tl.load(Y + offs, mask=mask, other=0.0)
        d = xv - yv
        s += tl.sum(d * d)
    tl.store(PART + pid, s)


@triton.jit
def _reduce_sinc_kernel(PART, OUT, P, BLOCK_P: tl.constexpr):
    offs = tl.arange(0, BLOCK_P)
    mask = offs < P
    vals = tl.load(PART + offs, mask=mask, other=0.0)
    total = tl.sum(vals)
    dist = tl.sqrt(total)
    pi = 3.141592653589793
    z = pi * dist
    nz = tl.where(z == 0.0, 1.0, z)
    val = tl.sin(z) / nz
    val = tl.where(z == 0.0, 1.0, val)
    tl.store(OUT, val)


def _next_pow2(n):
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        n_elem = x.numel()
        NPROG = 256
        # strided loop over 256 programs: complete when NPROG*BLOCK_SIZE >= n_elem
        BLOCK_SIZE = _next_pow2((n_elem + NPROG - 1) // NPROG)
        dev = x.device
        part = torch.empty((NPROG,), device=dev, dtype=torch.float32)
        out = torch.empty((), device=dev, dtype=torch.float32)
        _partial_sum_kernel[(NPROG,)](x, y, part, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        BLOCK_P = _next_pow2(NPROG)
        _reduce_sinc_kernel[(1,)](part, out, NPROG, BLOCK_P=BLOCK_P)
        return out
