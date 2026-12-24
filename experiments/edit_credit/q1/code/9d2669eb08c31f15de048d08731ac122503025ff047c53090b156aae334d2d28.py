import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, n_elem, reduction_ratio,
                        BLOCK_SIZE: tl.constexpr):
    """Per-element grid-stride deg2rad/scale pass plus a scalar min reduction.

    Fixed grid of 256 programs. Each program strides the flattened tensor in
    BLOCK_SIZE tiles (loop bound uses tl.num_programs(0)); per element it updates
    a running scalar min via tl.min(v) (a proper block reduce to a scalar, so the
    loop-carried accumulator stays a scalar), computes the elementwise output
    y = deg2rad(v) / reduction_ratio, and stores the whole transformed tile (real
    tl.load / tl.store). Program 0 combines the per-program partial mins into the
    global min, re-derives deg2rad(gmin)/reduction_ratio, and stores it into a
    dedicated 0-dim result buffer.
    """
    pid = tl.program_id(0)
    np = tl.num_programs(0)
    DEGRAD: tl.constexpr = 3.141592653589793 / 180.0
    m = tl.full((), float("inf"), dtype=tl.float32)
    for start in tl.range(pid * BLOCK_SIZE, n_elem, np * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elem
        v = tl.load(X + offs, mask=mask)
        m = tl.minimum(m, tl.min(v))
        y = (v * DEGRAD) / reduction_ratio
        tl.store(OUT + offs, y, mask=mask)
    tl.store(OUT + n_elem + pid, m)
    if pid == 0:
        for s in tl.range(1, np, 1):
            m = tl.minimum(m, tl.load(OUT + n_elem + s))
        tl.store(OUT + n_elem + 0, (m * DEGRAD) / reduction_ratio)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = float(reduction_ratio)

    def forward(self, x):
        n_elem = x.numel()
        device = x.device
        x_flat = x.reshape(-1)

        BLOCK_SIZE = 1024
        nprog = 256  # fixed grid (do not wrap the grid size in min)
        # elementwise transformed buffer + per-program partial mins + scalar slot
        buf = torch.empty(n_elem + nprog, dtype=x.dtype, device=device)

        _min_deg2rad_kernel[(nprog,)](x_flat, buf, n_elem,
                                      self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)

        result = buf[n_elem + 0:n_elem + 1].reshape(())
        return result
