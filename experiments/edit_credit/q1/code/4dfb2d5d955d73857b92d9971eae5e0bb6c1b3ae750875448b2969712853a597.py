import torch
import triton
import triton.language as tl


@triton.jit
def _sinc_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < numel
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
    diff = xv - yv
    dist = tl.sqrt(tl.sum(diff * diff, 0))
    # torch.sinc(d) = sin(pi*d)/(pi*d), with sinc(0)=1
    arg = dist * 3.141592653589793
    res = tl.where(arg == 0.0, 1.0, tl.sin(arg) / arg)
    out_ptr = out_ptr + tl.zeros((), tl.int64)
    tl.store(out_ptr, res)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        numel = x.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _sinc_kernel[(1,)](x, y, out, numel, BLOCK_SIZE=1024)
        return out
