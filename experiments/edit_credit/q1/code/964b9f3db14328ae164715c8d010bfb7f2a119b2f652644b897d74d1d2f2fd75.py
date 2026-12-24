import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _acos_sigmoid_kernel(X, OUT, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N
    x = tl.load(X + offs, mask=mask)
    # acos in [-pi/2, pi/2] for |x|<=1
    acosx = tl.math.acos(x)
    # sigmoid = expit(acosx) = 1 / (1 + exp(-acosx))
    y = 1.0 / (1.0 + tl.math.exp(-acosx))
    tl.store(OUT + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N = x.numel()
        xk = x.contiguous()
        ok = out.view(-1)
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _acos_sigmoid_kernel[grid](xk.view(-1), ok, N, BLOCK_SIZE=BLOCK_SIZE)
        return out


def get_inputs():
    batch_size = 128
    input_size = 128
    x = torch.randn(batch_size, input_size)
    x = torch.clamp(x, -0.9999, 0.9999)
    return [x]


def get_init_inputs():
    return []
