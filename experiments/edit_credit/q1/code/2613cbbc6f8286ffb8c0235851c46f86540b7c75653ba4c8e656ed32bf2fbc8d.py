import torch
import triton
import triton.language as tl


@triton.jit
def _dist_sinc_kernel(x_ptr, y_ptr, out_ptr, N, PI, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    start = 0
    while start < N:
        idx = start + offs
        m = idx < N
        xv = tl.load(x_ptr + idx, mask=m, other=0.0)
        yv = tl.load(y_ptr + idx, mask=m, other=0.0)
        d = xv - yv
        acc += d * d
        start += BLOCK_SIZE
    total = tl.sum(acc)
    dist = tl.sqrt(total)
    pi_dist = PI * dist
    sinc = tl.sin(pi_dist) / pi_dist
    tl.store(out_ptr, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.PI = 3.141592653589793

    def forward(self, x, y):
        device = x.device
        N = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        out = torch.empty((), dtype=torch.float32, device=device)
        _dist_sinc_kernel[(1,)](x, y, out, N, self.PI, BLOCK_SIZE=1024)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
