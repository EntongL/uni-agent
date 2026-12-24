import torch
import triton
import triton.language as tl


@triton.jit
def _min_reduce_kernel(X, PARTIAL, chunk_size, BLOCK_SIZE: tl.constexpr):
    """One contiguous masked vector load per program, reduce to a partial min."""
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * chunk_size
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < chunk_size
    vals = tl.load(X + offs, mask=mask)
    m = tl.min(vals, 0)
    tl.store(PARTIAL + pid, m)


@triton.jit
def _min_finish_kernel(PARTIAL, OUT, npart, reduction_ratio, PAD: tl.constexpr):
    """Combine per-program partial mins into the global min, deg2rad, scale."""
    offs = tl.arange(0, PAD)
    mask = offs < npart
    vals = tl.load(PARTIAL + offs, mask=mask, other=float("inf"))
    gmin = tl.min(vals, 0)
    rad = gmin * (3.141592653589793 / 180.0)
    result = rad / reduction_ratio
    tl.store(OUT, result)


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

        npart = max(1, min(triton.cdiv(n_elem, 256), 1024))
        chunk_size = (n_elem + npart - 1) // npart
        BLOCK = max(16, _next_pow2(chunk_size))
        PAD = _next_pow2(npart)
        partial = torch.empty(npart, dtype=x.dtype, device=device)

        _min_reduce_kernel[(npart,)](x_flat, partial, chunk_size, BLOCK_SIZE=BLOCK)
        _min_finish_kernel[(1,)](partial, out, npart, self.reduction_ratio, PAD=PAD)
        return out
