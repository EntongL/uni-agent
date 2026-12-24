import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, PI, BLOCK_SIZE: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, BLOCK_SIZE)).to(tl.float32)
    y = tl.load(y_ptr + tl.arange(0, BLOCK_SIZE)).to(tl.float32)
    diff = x - y
    sq = diff * diff
    dist = tl.sqrt(tl.sum(sq, 0))
    val = dist * PI
    val = tl.sin(val) / val
    out_ptr[0] = val.to(tl.float32)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _dist_sinc_kernel[(1,)](x, y, out, 3.141592653589793, BLOCK_SIZE=BLOCK_SIZE)
        return out
