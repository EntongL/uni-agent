import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, OUT, N, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offs
        mask = idx < N
        xv = tl.load(X + idx, mask=mask, other=0.0)
        yv = tl.load(Y + idx, mask=mask, other=0.0)
        d = xv - yv
        acc += d * d
    total = tl.sum(acc, axis=0)
    dist = tl.sqrt(total)
    pi = 3.14159265358979323846264338327950288419716939937510582097494459230
    z = pi * dist
    # sinc(dist) = sin(pi*dist) / (pi*dist), with sinc(0) = 1
    sinz = tl.sin(z)
    result = sinz / z
    result = tl.where(z == 0.0, 1.0, result)
    tl.store(OUT, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(max(N, 1))
        out = torch.empty((), device=x.device, dtype=x.dtype)
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
