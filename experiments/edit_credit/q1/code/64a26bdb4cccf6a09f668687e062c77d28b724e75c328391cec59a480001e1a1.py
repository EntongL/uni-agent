import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # accumulate sum of (x - y)^2 over the whole flattened tensor
    acc = tl.zeros((), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        xv = tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        d = xv - yv
        acc += tl.sum(d * d)
    distance = tl.sqrt(acc)
    # torch.sinc(t) = sin(pi * t) / (pi * t), with sinc(0) = 1
    pi_t = 3.141592653589793 * distance
    result = tl.where(distance == 0, 1.0, tl.sin(pi_t) / pi_t)
    tl.store(out_ptr, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        out = torch.empty((), device=x.device, dtype=torch.float32)
        N = x.numel()
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK=4096)
        return out
