import torch
import triton
import triton.language as tl


@triton.jit
def _partial_sum_kernel(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    d = x - y
    tl.store(out_ptr + pid, tl.sum(d * d))


@triton.jit
def _sinc_kernel(ps_ptr, out_ptr, NUM, PI, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < NUM
    s = tl.load(ps_ptr + offs, mask=mask, other=0.0)
    total = tl.sum(s)
    dist = tl.sqrt(total)
    pi_dist = PI * dist
    sinc = tl.sin(pi_dist) / pi_dist
    tl.store(out_ptr + 0, sinc)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.PI = 3.141592653589793

    def forward(self, x, y):
        device = x.device
        N = x.numel()
        x = x.contiguous()
        y = y.contiguous()
        BLOCK_SIZE = 1024
        NUM = (N + BLOCK_SIZE - 1) // BLOCK_SIZE
        partials = torch.empty(NUM, dtype=torch.float32, device=device)
        out = torch.empty((), dtype=torch.float32, device=device)
        _partial_sum_kernel[(NUM,)](x, y, partials, N, BLOCK_SIZE=BLOCK_SIZE)
        RB = max(16, 1 << (NUM - 1).bit_length())
        _sinc_kernel[(1,)](partials, out, NUM, self.PI, BLOCK_SIZE=RB)
        return out


def get_inputs():
    x = torch.randn(64, 128)
    y = torch.randn(64, 128)
    return [x, y]


def get_init_inputs():
    return []
