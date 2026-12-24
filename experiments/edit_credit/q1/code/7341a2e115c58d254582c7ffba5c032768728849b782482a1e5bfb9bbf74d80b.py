import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, SCRATCH, n_elem, reduction_ratio,
                        BLOCK_SIZE: tl.constexpr):
    """Grid-stride reduce of the elementwise min, then deg2rad and scale.

    Each program reduces a strided tile of X into a per-program partial min,
    stored to SCRATCH[pid] (one value per program). Program 0 then reads every
    slot, takes the global min, applies deg2rad (x*pi/180) and divides by
    reduction_ratio, and writes the final scalar to OUT.
    """
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    x_base = X + pid * BLOCK_SIZE
    m = tl.full((), float("inf"), dtype=tl.float32)
    for i in tl.range(0, n_elem, num_prog * BLOCK_SIZE):
        offs = i + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        vals = tl.load(x_base + offs, mask=mask)
        m = tl.minimum(m, tl.min(vals, 0))
    tl.store(SCRATCH + pid, m)
    if pid == 0:
        poffs = tl.arange(0, num_prog)
        pm = tl.load(SCRATCH + poffs)
        gmin = tl.min(pm, 0)
        rad = gmin * (3.141592653589793 / 180.0)
        result = rad / reduction_ratio
        tl.store(OUT + 0, result)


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
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        scratch = torch.empty(grid[0], dtype=x.dtype, device=device)
        _min_deg2rad_kernel[grid](x_flat, out, scratch, n_elem,
                                  self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out
