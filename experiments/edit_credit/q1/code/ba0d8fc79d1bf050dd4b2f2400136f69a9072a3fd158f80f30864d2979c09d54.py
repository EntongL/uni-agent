import torch
import triton
import triton.language as tl


# Fixed parallelism: GRID1 strided elementwise-floor partial-max programs.
GRID1 = 256


@triton.jit
def _fmax_strided_partial(x_ptr, part_ptr, N, ITERTILES, TILE: tl.constexpr):
    # Program p owns a strided set of flat positions: base = p, step = GRID1.
    # It walks ITERTILES tiles of TILE consecutive-in-stride elements each.
    p = tl.program_id(0)
    NP = tl.num_programs(0)
    NEG = float("-inf")
    m = tl.full((), NEG, dtype=tl.float32)
    for tt in tl.range(0, ITERTILES):
        # linear stride-index within this program: elements p + NP*(tt*TILE + j)
        j = tl.arange(0, TILE)
        linear = tt * TILE + j
        idx = p + NP * linear
        mask = idx < N
        x = tl.load(x_ptr + idx, mask=mask, other=NEG)
        fx = tl.floor(x)
        m = tl.maximum(m, tl.max(fx, 0))
    tl.store(part_ptr + p, m)


@triton.jit
def _fmax_combine(part_ptr, out_ptr, NP, CPB: tl.constexpr):
    # Single program reduces NP (<=256) partials into the scalar output.
    NEG = float("-inf")
    m = tl.full((), NEG, dtype=tl.float32)
    for c in tl.range(0, NP // CPB + 1):
        offs = c * CPB + tl.arange(0, CPB)
        mask = offs < NP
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

        NP = GRID1
        # elements per program (strided) ~ ceil(N / NP); tile them in TILE chunks
        per_prog = (N + NP - 1) // NP
        TILE = 32
        ITERTILES = (per_prog + TILE - 1) // TILE

        part = torch.empty((NP,), dtype=torch.float32, device=xf.device)
        _fmax_strided_partial[(NP,)](xf, part, N, ITERTILES, TILE=TILE)

        CPB = _next_pow2(NP)
        _fmax_combine[(1,)](part, out, NP, CPB=CPB)

        return out
