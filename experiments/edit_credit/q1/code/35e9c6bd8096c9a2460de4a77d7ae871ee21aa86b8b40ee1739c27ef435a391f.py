import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, PI, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs).to(tl.float32)
    y = tl.load(y_ptr + offs).to(tl.float32)
    diff = x - y
    sq = diff * diff
    dist = tl.sqrt(tl.sum(sq, 0))
    val = dist * PI
    val = tl.sin(val) / val
    return val


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(N)
        val = _dist_sinc_kernel[(1,)](x, y, 3.141592653589793, BLOCK_SIZE=BLOCK_SIZE)
        return float(val)
