import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator:
#   x = torch.floor(x)
#   x = torch.max(x)        # global reduction -> 0-d scalar tensor (dtype of x)
#
# We compute floor elementwise then a global max, exactly mirroring the two
# torch ops. Two-stage Triton reduction:
#   stage 1 (_fm_partial): fixed grid of P programs. Program p strided-loops
#            over flat element-tiles {p, p+P, p+2P, ...}; per tile it masks the
#            load against n_elements, floors, block-maxes, and folds into a
#            program-local scalar max. Stores one partial per program.
#   stage 2 (_fm_final): single program max-reduces the P partials into out[0].
# ---------------------------------------------------------------------------


@triton.jit
def _fm_partial(
    x_ptr,
    part_ptr,
    n_elements,
    n_tiles,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    NEG = float("-inf")
    ar = tl.arange(0, BLOCK_SIZE)
    acc = NEG

    t = pid
    while t < n_tiles:
        base = t * BLOCK_SIZE
        eoffs = base + ar                      # absolute element offsets
        m = eoffs < n_elements
        vals = tl.load(x_ptr + eoffs, mask=m, other=NEG)
        vals = tl.floor(vals)
        acc = tl.maximum(acc, tl.max(vals))
        t += nprog

    tl.store(part_ptr + pid, acc)


@triton.jit
def _fm_final(
    part_ptr,
    out_ptr,
    P,
    BLOCK_SIZE: tl.constexpr,
):
    NEG = float("-inf")
    ar = tl.arange(0, BLOCK_SIZE)
    acc = NEG
    for s in tl.range(0, P, BLOCK_SIZE):
        offs = s + ar
        m = offs < P
        v = tl.load(part_ptr + offs, mask=m, other=NEG)
        acc = tl.maximum(acc, tl.max(v))
    tl.store(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xc = x.contiguous()
        n_elements = int(xc.numel())
        dev = xc.device
        dt = xc.dtype

        out = torch.empty((), device=dev, dtype=dt)

        if n_elements == 0:
            # Reference torch.max(empty) raises; keep a defined no-crash path.
            out.fill_(float("-inf"))
            return out

        BS = 1024                       # elements per element-tile
        n_tiles = (n_elements + BS - 1) // BS

        # Fixed program count for stage 1; the while-loop tiles the rest.
        P = 32
        part = torch.empty(P, device=dev, dtype=dt)

        _fm_partial[(P,)](xc, part, n_elements, n_tiles, BLOCK_SIZE=BS)

        # stage 2 single program; BLOCK covers P in one shot (P is a pow2<=32).
        fbs = max(16, triton.next_power_of_2(P))
        _fm_final[(1,)](part, out, P, BLOCK_SIZE=fbs)

        return out
