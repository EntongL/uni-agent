import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, n_elem, ratio, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elem
    vals = tl.load(X + offs, mask=mask)
    m = tl.min(vals)
    # deg2rad = * pi / 180, then / ratio
    result = m * (3.14159265358979323846264338327950288 / 180.0) / ratio
    tl.store(OUT + 0, result)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.reshape(-1)
        n_elem = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(n_elem, BLOCK_SIZE),)
        _min_deg2rad_kernel[grid](x, out, n_elem, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out
