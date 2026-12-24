import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_histc_kernel(X, H, add_scalar, N, BLOCK_SIZE: tl.constexpr):
    # X: (N,) contiguous float32. H: (10,) int64 (pre-zeroed).
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    m = offs < N
    x = tl.load(X + offs, mask=m)
    ys = x + add_scalar
    lo = tl.where(ys >= 0.0, ys, 0.0)
    hi = tl.where(ys <= 1.0, ys, 1.0)
    b = tl.minimum((lo * 10.0).to(tl.int32), 9)
    b = tl.where(m, b, 0)
    tl.atomic_add(H + b, 1, mask=m)


def _pick_grid(n: int, block_size: int, max_progs: int = 65535) -> int:
    full = n // block_size
    if full >= max_progs:
        return max_progs
    if full == 0:
        return 1
    rem = n - full * block_size
    extra = (rem + block_size - 1) // block_size
    return full + extra


def _pick_block(n: int, max_progs: int = 65535) -> int:
    b = 1024
    while _pick_grid(n, b, max_progs) > max_progs:
        b *= 2
    return b


class ModelNew(nn.Module):
    def __init__(self, add_scalar):
        super().__init__()
        self.add_scalar = add_scalar

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        dev = x.device
        h = torch.zeros(10, dtype=torch.int64, device=dev)
        bs = _pick_block(N)
        g = _pick_grid(N, bs)
        _add_histc_kernel[(g,)](x, h, float(self.add_scalar), N, BLOCK_SIZE=bs)
        return h


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1.0]
