import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = xv - yv
    sum_sq = tl.sum(d * d, axis=0)
    distance = tl.sqrt(sum_sq)
    PI = 3.141592653589793238462643383279502884
    result = tl.sin(PI * distance) / (PI * distance)
    result = tl.where(distance == 0.0, 1.0, result)
    tl.store(out_ptr, result)


def _sinc_distance(x, y):
    x = x.contiguous()
    y = y.contiguous()
    N = x.numel()
    out = torch.empty((), device=x.device, dtype=x.dtype)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        return _sinc_distance(x, y)
