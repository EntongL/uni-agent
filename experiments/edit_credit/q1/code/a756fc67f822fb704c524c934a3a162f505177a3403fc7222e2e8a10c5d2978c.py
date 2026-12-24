import torch
import triton
import triton.language as tl


@triton.jit
def _floor_max_partial(x_ptr, part_ptr, N, ITERS, TILE: tl.constexpr):
    # Program p reduces ITERS consecutive tiles of width TILE, stores one partial max.
    p = tl.program_id(0)
    NEG = float("-inf")
    m = tl.full((), NEG, dtype=tl.float32)
    start_tile = p * ITERS
    for it in tl.range(0, ITERS):
        tile = start_tile + it
        offs = tile * TILE + tl.arange(0, TILE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=NEG)
        fx = tl.floor(x)
        m = tl.maximum(m, tl.max(fx, 0))
    tl.store(part_ptr + p, m)


@triton.jit
def _floor_max_combine(part_ptr, out_ptr, P, CPB: tl.constexpr):
    # Single program reduces all P partials (P <= 256) into the scalar output.
    NEG = float("-inf")
    m = tl.full((), NEG, dtype=tl.float32)
    for c in tl.range(0, tl.cdiv(P, CPB)):
        offs = c * CPB + tl.arange(0, CPB)
        mask = offs < P
        v = tl.load(part_ptr + offs, mask=mask, other=NEG)
        m = tl.maximum(m, tl.max(v, 0))
    tl.store(out_ptr, m.to(out_ptr.dtype.element_ty))


def _next_pow2(n):
    r = 1
    while r < n:
        r *= 2
    return r


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xf = x.contiguous()
        N = xf.numel()
        out = torch.empty((), dtype=xf.dtype, device=xf.device)
        if N == 0:
            return out

        TILE = 1024
        n_tiles = (N + TILE - 1) // TILE
        P = min(n_tiles, 256)
        ITERS = (n_tiles + P - 1) // P

        part = torch.empty((P,), dtype=torch.float32, device=xf.device)
        _floor_max_partial[(P,)](xf, part, N, ITERS, TILE=TILE)

        CPB = max(1, _next_pow2(P))
        _floor_max_combine[(1,)](part, out, P, CPB=CPB)

        return out
