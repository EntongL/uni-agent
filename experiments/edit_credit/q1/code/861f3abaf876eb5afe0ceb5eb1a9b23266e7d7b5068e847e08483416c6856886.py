import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sqrt_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    diff = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        y = tl.load(y_ptr + idx, mask=mask, other=0.0)
        d = x - y
        diff += d * d
    dist = tl.sqrt(tl.sum(diff))
    tl.store(out_ptr, dist)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        n = x.numel()
        _dist_sqrt_kernel[(1,)](x, y, out, n, BLOCK=1024)
        return out
