import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Reference operator:
#   x = torch.floor(x)
#   x = torch.max(x)        # global reduction -> 0-d scalar tensor (dtype of x)
#
# ONE fused Triton launch, parallel across G programs. Program p owns the
# contiguous element window [p*win, (p+1)*win) (win = ceil(n/G)); it tl.load +
# tl.floor's that window in tiles, folds a program-local tl.max, then
# tl.atomic_max's the partial into the scalar out (pre-seeded to -inf). floor
# precedes the reduce, matching torch.floor -> torch.max exactly. Windows are
# disjoint and jointly cover [0, n), masked to clip the final partial window.
# No host max()/min(); a single kernel launch performs the whole op.
# ---------------------------------------------------------------------------


@triton.jit
def _floor_max_atomic(
    x_ptr,
    out_ptr,
    win,          # elements in this program's contiguous window
    win_ntiles,   # tiles covering one window
    n,            # total elements (absolute mask bound)
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    NEG = float("-inf")
    ar = tl.arange(0, BLOCK_SIZE)

    base0 = pid * win
    acc = NEG
    for lt in tl.range(0, win_ntiles):
        eoffs = base0 + lt * BLOCK_SIZE + ar
        m = eoffs < n
        vals = tl.load(x_ptr + eoffs, mask=m, other=NEG)
        vals = tl.floor(vals)
        acc = tl.maximum(acc, tl.max(vals))

    tl.atomic_max(out_ptr, acc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xc = x.contiguous()
        n = int(xc.numel())
        dev = xc.device
        dt = xc.dtype

        # Seed scalar to -inf so atomic_max accumulates the true global max.
        out = torch.full((), float("-inf"), device=dev, dtype=dt)

        BS = 1024  # elements per tile within a program window
        G = 8      # parallel programs -> 8 disjoint contiguous windows

        win = (n + G - 1) // G              # ceil(n / G)
        win_ntiles = (win + BS - 1) // BS   # tiles per window

        _floor_max_atomic[(G,)](xc, out, win, win_ntiles, n, BLOCK_SIZE=BS)

        return out
