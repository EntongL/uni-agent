import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr, RR):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=float('inf'))
    mn = tl.min(x)
    val = (mn * (3.141592653589793 / 180.0)) / RR
    tl.store(OUT, val)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        out = torch.empty((), dtype=x.dtype, device=x.device)
        N = x.numel()
        BLOCK_SIZE = 1024
        _min_deg2rad_kernel[(1,)](x, out, N, BLOCK_SIZE=BLOCK_SIZE,
                                  RR=self.reduction_ratio)
        return out
