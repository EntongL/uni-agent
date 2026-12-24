import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, N, RATIO, BLOCK_SIZE: tl.constexpr):
    mask = tl.arange(0, BLOCK_SIZE) < N
    vals = tl.load(X + tl.arange(0, BLOCK_SIZE), mask=mask, other=float('inf'))
    mn = tl.min(vals)
    rad = mn * (3.14159265358979323846 / 180.0)
    val = rad / RATIO
    tl.store(OUT + 0, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(max(1, N))
        _min_deg2rad_kernel[(1,)](x, out, N, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out.view(())
