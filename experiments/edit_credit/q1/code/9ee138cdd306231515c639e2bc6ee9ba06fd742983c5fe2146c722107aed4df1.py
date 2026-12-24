import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, acc_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    total = 0.0
    for start in range(0, n, BLOCK_SIZE):
        base = start + offs
        mask = base < n
        xv = tl.load(x_ptr + base, mask=mask, other=0.0)
        yv = tl.load(y_ptr + base, mask=mask, other=0.0)
        d = xv - yv
        total += tl.sum(d * d, axis=0)
    tl.atomic_add(acc_ptr, total)
    acc = tl.atomic_add(acc_ptr, 0.0)
    tl.atomic_xchg(acc_ptr, 0.0)
    distance = tl.sqrt(acc)
    pi = 3.141592653589793
    pd = pi * distance
    out = tl.where(distance == 0.0, 1.0, tl.sin(pd) / pd)
    tl.store(out_ptr, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        device = x.device
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        n = xf.numel()
        acc = torch.zeros(1, device=device, dtype=torch.float32)
        out = torch.empty(1, device=device, dtype=torch.float32)
        _dist_sinc_kernel[(1,)](xf, yf, acc, out, n, BLOCK_SIZE=8192, num_warps=1)
        return out[0]
