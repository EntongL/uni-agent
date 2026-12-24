import torch
import triton
import triton.language as tl


@triton.jit
def _deg2rad_min_reduce_kernel(X, OUT, RATIO, n_elements, BLOCK_SIZE: tl.constexpr):
    """Single-program reduction: global min of X, then deg2rad(min)/ratio -> scalar OUT."""
    offs = tl.arange(0, BLOCK_SIZE)
    m = tl.full((BLOCK_SIZE,), float("inf"), dtype=X.dtype.element_ty)
    for start in range(0, n_elements, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_elements
        vals = tl.load(X + idx, mask=mask, other=float("inf"))
        m = tl.minimum(m, vals)
    min_val = tl.min(m, axis=0)
    # deg2rad: multiply by pi/180
    rad_val = min_val * (3.14159265358979323846 / 180.0)
    result = rad_val / RATIO
    tl.store(OUT, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.reshape(-1)
        n = x.numel()
        BLOCK_SIZE = 256
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _deg2rad_min_reduce_kernel[(1,)](x, out, self.reduction_ratio, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
