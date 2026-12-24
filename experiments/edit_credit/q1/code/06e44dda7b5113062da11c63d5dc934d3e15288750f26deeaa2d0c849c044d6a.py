import torch
import triton
import triton.language as tl


@triton.jit
def _min_kernel(x_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    base = tl.program_id(0) * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=float("inf"))
    m = tl.min(x)
    tl.atomic_min(out_ptr, m)


@triton.jit
def _deg2rad_kernel(out_ptr, ratio, DEG2RAD):
    m = tl.load(out_ptr)
    r = m * DEG2RAD
    r = r / ratio
    tl.store(out_ptr, r)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_ratio):
        super().__init__()
        self.input_size = input_size
        self.reduction_ratio = reduction_ratio

    def forward(self, x):
        x = x.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        out.fill_(float("inf"))
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _min_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
        ratio = float(self.reduction_ratio)
        _deg2rad_kernel[(1,)](out, ratio, DEG2RAD=3.14159265358979323846 / 180.0)
        return out
