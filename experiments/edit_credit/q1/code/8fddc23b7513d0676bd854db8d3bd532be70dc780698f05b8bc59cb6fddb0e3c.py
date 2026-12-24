import torch
import triton
import triton.language as tl


@triton.jit
def _min_deg2rad_kernel(x_ptr, out_ptr, N, reduction_ratio, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    m = tl.min(x, 0)
    rad = m * (3.141592653589793 / 180.0)
    res = rad / reduction_ratio
    rvec = tl.full((BLOCK_SIZE,), res, dtype=x.dtype)
    smask = offs == 0
    tl.store(out_ptr + offs, rvec, mask=smask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super(ModelNew, self).__init__()
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        if N > BLOCK_SIZE:
            BLOCK_SIZE = 1024 * ((N + 1023) // 1024)
        _min_deg2rad_kernel[(1,)](x, out, N, self.reduction_ratio, BLOCK_SIZE=BLOCK_SIZE)
        return out
