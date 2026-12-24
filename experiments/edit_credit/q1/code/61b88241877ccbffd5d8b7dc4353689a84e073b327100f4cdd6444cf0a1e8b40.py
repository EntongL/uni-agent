import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_dist_kernel(x_ptr, y_ptr, out_ptr, PI, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs).to(tl.float32)
    y = tl.load(y_ptr + offs).to(tl.float32)
    diff = x - y
    sq = diff * diff
    dist = tl.sqrt(tl.sum(sq, 0))
    val = dist * PI
    out = tl.sin(val) / val
    tl.store(out_ptr + offs, out)


@triton.jit
def _sum_kernel(in_ptr, out_ptr, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    v = tl.load(in_ptr + offs).to(tl.float32)
    s = tl.sum(v, 0)
    tl.store(out_ptr + offs, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        BS = triton.next_power_of_2(N)
        temp = torch.empty(BS, device=x.device, dtype=x.dtype)
        out = torch.empty(BS, device=x.device, dtype=x.dtype)
        _sinc_dist_kernel[(1,)](x, y, temp, 3.141592653589793, BLOCK_SIZE=BS)
        _sum_kernel[(1,)](temp, out, BLOCK_SIZE=BS)
        return out.mean()
