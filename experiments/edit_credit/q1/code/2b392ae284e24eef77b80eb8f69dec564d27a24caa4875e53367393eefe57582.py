import torch
import triton
import triton.language as tl


@triton.jit
def _dist_kernel(x_ptr, y_ptr, dist_ptr, N, PI, BLOCK_SIZE: tl.constexpr):
    # Single program computes the Euclidean distance torch.dist(x, y) over the
    # whole flattened tensor using a fixed-size tile loop, then applies the
    # normalized sinc  sinc(z) = sin(pi*z) / (pi*z)  and stores the scalar.
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        m = (start + offs) < N
        xv = tl.load(x_ptr + start + offs, mask=m, other=0.0).to(tl.float32)
        yv = tl.load(y_ptr + start + offs, mask=m, other=0.0).to(tl.float32)
        d = xv - yv
        acc += d * d
    dist = tl.sqrt(tl.sum(acc, 0))
    val = tl.sin(PI * dist) / (PI * dist)
    tl.store(dist_ptr, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        out = torch.empty(1, device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 4096
        _dist_kernel[(1,)](x, y, out, N, 3.141592653589793, BLOCK_SIZE=BLOCK_SIZE)
        return out[0]
