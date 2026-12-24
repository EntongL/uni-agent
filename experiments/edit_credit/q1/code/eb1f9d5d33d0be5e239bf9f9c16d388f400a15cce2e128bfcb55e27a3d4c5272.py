import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _log1p_erf_kernel(X, Y, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    x = libdevice.log1p(x)
    x = libdevice.erf(x)
    tl.store(Y + offs, x, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        N = x.numel()
        BLOCK_SIZE = 1024
        _log1p_erf_kernel[(256,)](x, y, N, BLOCK_SIZE=BLOCK_SIZE)
        return y


def get_init_inputs():
    return [1]


def get_inputs():
    return [torch.randn(get_init_inputs()[0])]
