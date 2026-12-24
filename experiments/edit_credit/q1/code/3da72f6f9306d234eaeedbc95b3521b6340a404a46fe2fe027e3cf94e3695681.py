import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    # result = torch.sinc(torch.dist(x, y));  torch.dist is the L2 norm
    # torch.dist(x, y) = sqrt(sum_i (x_i - y_i)^2)
    # torch.sinc(d)    = sin(pi * d) / (pi * d), with sinc(0) = 1
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    y = tl.load(Y + offs, mask=mask, other=0.0)
    diff = x - y
    ssq = tl.sum(diff * diff)
    dist = tl.sqrt(ssq)
    pi = 3.14159265358979323846
    arg = pi * dist
    val = tl.where(arg == 0.0, 1.0, tl.sin(arg) / arg)
    tl.store(Out, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        xf = x.reshape(-1)
        yf = y.reshape(-1)
        n = xf.numel()
        out = torch.empty((), device=x.device, dtype=x.dtype)
        BLOCK_SIZE = triton.next_power_of_2(n)
        _dist_sinc_kernel[(1,)](xf, yf, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
