import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, n_elem, BLOCK_SIZE: tl.constexpr):
    # Single fused kernel: accumulate the squared L2 norm over tiles, then
    # compute dist = sqrt(sum) and sinc(dist) = sin(pi*dist)/(pi*dist).
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((), dtype=tl.float32)
    for start in range(0, n_elem, BLOCK_SIZE):
        idx = start + offs
        mask = idx < n_elem
        x = tl.load(X + idx, mask=mask, other=0.0)
        y = tl.load(Y + idx, mask=mask, other=0.0)
        d = x - y
        acc += tl.sum(d * d, 0)
    total = tl.maximum(acc, 0.0)
    dist = tl.sqrt(total)
    t = 3.141592653589793 * dist
    s = tl.sin(t) / t
    tl.store(OUT + 0, s)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        dev = x.device
        x32 = x.to(torch.float32)
        y32 = y.to(torch.float32)
        n_elem = x32.numel()
        BLOCK_SIZE = 1024
        out = torch.empty((), device=dev, dtype=torch.float32)
        _dist_sinc_kernel[(1,)](x32, y32, out, n_elem, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(())
