import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, SCRATCH, n_elem, num_prog, reduction_ratio,
                        BLOCK_SIZE: tl.constexpr, PAD: tl.constexpr):
    """Grid-stride reduce of the elementwise min, then deg2rad and scale.

    Each program reduces a strided tile of X into a per-program partial min and
    stores it to SCRATCH[pid]. Program 0 reads the fixed-length (PAD, a power of
    two >= num_prog) slot range, takes the global min, applies deg2rad
    (x*pi/180) and divides by reduction_ratio, then writes the scalar to OUT.
    """
    pid = tl.program_id(0)
    num_prog_v = num_prog
    x_base = X + pid * BLOCK_SIZE
    m = tl.full((), float("inf"), dtype=tl.float32)
    for i in tl.range(0, n_elem, num_prog_v * BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        vals = tl.load(x_base + offs, mask=mask)
        m = tl.minimum(m, tl.min(vals, 0))
    tl.store(SCRATCH + pid, m)
    if pid == 0:
        poffs = tl.arange(0, PAD)
        pmask = poffs < num_prog_v
        pm = tl.load(SCRATCH + poffs, mask=pmask, other=float("inf"))
        gmin = tl.min(pm, 0)
        rad = gmin * (3.141592653589793 / 180.0)
        result = rad / reduction_ratio
        tl.store(OUT + 0, result)


def _next_pow2(x):
    p = 1
    while p < x:
        p *= 2
    return p


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = float(reduction_ratio)

    def forward(self, x):
        n_elem = x.numel()
        device = x.device
        x_flat = x.reshape(-1)
        out = torch.empty((), dtype=x.dtype, device=device)
        BLOCK_SIZE = 256
        # grid = ceil(n_elem/BLOCK_SIZE), capped so PAD (power-of-two >= grid)
        # stays a valid small constexpr and total grid < 65535.
        grid = triton.cdiv(n_elem, BLOCK_SIZE)
        grid = max(1, min(grid, 32768))
        PAD = _next_pow2(grid)
        scratch = torch.empty(grid, dtype=x.dtype, device=device)
        _min_deg2rad_kernel[(grid,)](x_flat, out, scratch, n_elem, grid,
                                     self.reduction_ratio,
                                     BLOCK_SIZE=BLOCK_SIZE, PAD=PAD)
        return out
