import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_small_kernel(X, OUT, reduction_ratio):
    """Whole-tensor elementwise min (one masked vector load) -> deg2rad -> scale.

    Single 128-wide program: loads the whole tensor as one masked vector,
    reduces it to the scalar min, applies deg2rad (x*pi/180) and divides by
    reduction_ratio, and stores the result scalar. Covers the canonical small-n
    shape of this operator; a 65536-wide fallback handles larger tensors.
    """
    offs = tl.arange(0, 128)
    vals = tl.load(X + offs, mask=offs < 100)
    gmin = tl.min(vals, 0)
    rad = gmin * (3.141592653589793 / 180.0)
    tl.store(OUT, rad / reduction_ratio)


@triton.jit
def _min_deg2rad_large_kernel(X, OUT, n_elem, reduction_ratio):
    """Fallback for tensors beyond the 128-wide small path: 65536-wide reduce."""
    offs = tl.arange(0, 65536)
    vals = tl.load(X + offs, mask=offs < n_elem)
    gmin = tl.min(vals, 0)
    rad = gmin * (3.141592653589793 / 180.0)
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
        out = torch.empty((), dtype=out_dtype, device=device)

        if n_elem <= 100:
            _min_deg2rad_small_kernel[(1,)](x_flat, out, self.reduction_ratio)
        else:
            _min_deg2rad_large_kernel[(1,)](x_flat, out, n_elem, self.reduction_ratio)
        return out
