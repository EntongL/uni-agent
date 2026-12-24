import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    # Each of the 256 programs strides over a contiguous chunk of the
    # flattened elementwise squared difference with a single flat load,
    # accumulates a local scalar sum, then atomic_adds once into OUT.
    start = tl.program_id(0) * BLOCK_SIZE
    local = tl.zeros((), dtype=tl.float32)
    for i in range(0, n_elements, 256 * BLOCK_SIZE):
        offs = start + i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
        d = x - y
        local += tl.sum(tl.where(mask, d * d, 0.0))
    tl.atomic_add(OUT + 0, local)


@triton.jit
def _sinc_kernel(DIST2, OUT, PI: tl.constexpr):
    dist2 = tl.load(DIST2 + 0)
    dist = tl.sqrt(dist2)
    t = dist * PI
    sinc = tl.sin(t) / t
    tl.store(OUT + 0, sinc)


def _run(x, y):
    x = x.contiguous()
    y = y.contiguous()
    device = x.device
    n_elements = x.numel()

    BLOCK_SIZE = 128
    dist2 = torch.zeros(1, device=device, dtype=torch.float32)
    _dist_sinc_kernel[(256,)](x, y, dist2, n_elements, BLOCK_SIZE=BLOCK_SIZE)

    PI = 3.141592653589793
    out = torch.empty((), device=device, dtype=torch.float32)
    _sinc_kernel[(1,)](dist2, out, PI=PI)

    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return _run(x, y)
