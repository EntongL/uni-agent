import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, n_elements, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    # Single program performs a full reduction over the flattened input.
    base = X
    n_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    local_min = tl.full((), float("inf"), tl.float32)
    for b in range(0, n_blocks):
        offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        vals = tl.load(base + offs, mask=mask, other=float("inf"))
        local_min = tl.minimum(local_min, tl.min(vals))
    rad_value = local_min * (3.14159265358979323846 / 180.0)
    new_value = rad_value / reduction_ratio
    tl.store(OUT, new_value)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x_flat = x.contiguous().view(-1)
        n_elements = x_flat.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _min_deg2rad_kernel[(1,)](
            x_flat,
            out,
            n_elements,
            self.reduction_ratio,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
