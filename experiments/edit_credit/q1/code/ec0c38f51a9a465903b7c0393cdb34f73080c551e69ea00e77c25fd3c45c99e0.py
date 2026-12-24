import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, numel, rr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mn = tl.full((), float("inf"), tl.float32)
    for start in range(0, numel, BLOCK_SIZE):
        m = start + offs
        mask = m < numel
        vals = tl.load(X + m, mask=mask, other=float("inf"))
        mn = tl.minimum(mn, tl.min(vals))
    rad = mn * (3.14159265358979323846 / 180.0)
    res = rad / rr
    tl.store(OUT, res)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty((), dtype=x.dtype, device=x.device)
        rr = float(self.reduction_ratio)
        numel = x.numel()
        _min_deg2rad_kernel[(1,)](x, out, numel, rr, BLOCK_SIZE=1024)
        return out
