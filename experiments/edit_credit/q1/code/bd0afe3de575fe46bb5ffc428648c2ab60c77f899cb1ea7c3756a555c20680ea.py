import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, PARTIAL, OUT, n_elem, reduction_ratio,
                        BLOCK_SIZE: tl.constexpr):
    """Grid-stride reduce of the elementwise min, then deg2rad and scale.

    Fixed grid of 256 programs: each strides the flattened tensor in BLOCK_SIZE
    tiles (loop bound uses tl.num_programs(0)), keeping a running scalar min and
    storing its partial to PARTIAL[pid]. Program 0 then reduces the 256 partials
    to the global min, applies deg2rad (x*pi/180) and divides by reduction_ratio,
    and stores the scalar result to OUT.
    """
    pid = tl.program_id(0)
    np = tl.num_programs(0)
    m = tl.full((), float("inf"), dtype=tl.float32)
    for start in tl.range(pid * BLOCK_SIZE, n_elem, np * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        vals = tl.load(X + offs, mask=offs < n_elem)
        m = tl.minimum(m, tl.min(vals, 0))
    tl.store(PARTIAL + pid, m)
    if pid == 0:
        for s in tl.range(1, np, 1):
            m = tl.minimum(m, tl.load(PARTIAL + s))
        rad = m * (3.141592653589793 / 180.0)
        tl.store(OUT, rad / reduction_ratio)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = float(reduction_ratio)

    def forward(self, x):
        n_elem = x.numel()
        device = x.device
        x_flat = x.reshape(-1)
        # Match reference return dtype: torch.min preserves x dtype for f32, but
        # torch.deg2rad promotes a 0-dim f64 scalar to f32.
        out_dtype = torch.float32 if x.dtype in (torch.float32, torch.float64) else x.dtype

        BLOCK_SIZE = 1024
        # Fixed grid of 256 programs (instructions: do not wrap the grid in min).
        nprog = 256
        partial = torch.empty(nprog, dtype=out_dtype, device=device)
        out = torch.empty((), dtype=out_dtype, device=device)

        _min_deg2rad_kernel[(nprog,)](x_flat, partial, out, n_elem,
                                      self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out
