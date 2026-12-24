import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    diff = x_ptr - y_ptr
    sq = diff * diff
    dist = tl.sqrt(tl.sum(sq, 0))
    val = dist * tl.pi
    val = tl.sin(val) / val
    out_ptr[0] = val


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out
