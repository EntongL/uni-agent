import torch
import triton
import triton.language as tl


@triton.jit
def _l2_sinc_kernel(x_ptr, y_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    ss = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for start in range(0, numel, BLOCK_SIZE):
        idx = start + offs
        mask = idx < numel
        x = tl.load(x_ptr + idx, mask=mask).to(tl.float32)
        y = tl.load(y_ptr + idx, mask=mask).to(tl.float32)
        d = x - y
        ss += d * d
    dist = tl.sqrt(tl.sum(ss))
    # torch.sinc(x) = sin(pi*x)/(pi*x)
    u = dist * 3.14159265358979323846264338327950288419716939937510
    out = tl.where(u == 0.0, 1.0, tl.sin(u) / u)
    oidx = tl.arange(0, BLOCK_SIZE)
    omask = oidx < 1
    tl.store(out_ptr + oidx, out.to(out_ptr.dtype.element_ty), mask=omask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        numel = x.numel()
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 1024
        _l2_sinc_kernel[(1,)](x, y, out, numel, BLOCK_SIZE=BLOCK_SIZE)
        return out
