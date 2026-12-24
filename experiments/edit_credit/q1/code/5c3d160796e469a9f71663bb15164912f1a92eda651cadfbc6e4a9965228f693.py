import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(xp, yp, op, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(xp + offs, mask=mask, other=0.0)
    y = tl.load(yp + offs, mask=mask, other=0.0)
    d = x - y
    ss = tl.sum(d * d)
    dist = tl.sqrt(ss)
    # torch.sinc(t) = sin(pi*t) / (pi*t), sinc(0) = 1
    arg = 3.14159265358979323846264338327950288419716939937510582097494459230781640625 * dist
    out = tl.where(arg == 0.0, 1.0, tl.sin(arg) / arg)
    tl.store(op, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = x.contiguous()
        y = y.contiguous()
        N = x.numel()
        BLOCK_SIZE = triton.next_power_of_2(N)
        out = torch.empty((), dtype=x.dtype, device=x.device)
        _dist_sinc_kernel[(1,)](x, y, out, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
