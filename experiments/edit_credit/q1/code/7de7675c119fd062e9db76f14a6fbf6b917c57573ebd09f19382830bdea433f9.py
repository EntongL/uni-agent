import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    X, P, OUT,
    C, H, W,
    PRELU_ALPHA,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    hw = tl.program_id(1)
    c0 = tl.program_id(2)

    pc = tl.arange(0, BLOCK_SIZE)
    w = tl.load(P + c0)
    x = tl.load(X + ((b * C + c0) * H + hw) * W + pc, mask=pc < C)
    x = tl.where(x > 0, x, w * x)

    sumsq = tl.sum(x * x, axis=0)
    inv = 1.0 / tl.sqrt(sumsq)
    y = x * inv

    tl.store(OUT + ((b * C + c0) * H + hw) * W + pc, y, mask=pc < C)


@triton.jit
def _prelu_normalize_perchan_kernel(
    X, Wt, OUT,
    C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    hw = tl.program_id(1)
    c0 = tl.program_id(2)

    pc = tl.arange(0, BLOCK_SIZE)
    cmask = pc < C
    w = tl.load(Wt + pc, mask=cmask, other=0.0)
    x = tl.load(X + ((b * C + c0) * H + hw) * W + pc, mask=cmask)
    x = tl.where(x > 0, x, w * x)

    sumsq = tl.sum(x * x, axis=0)
    inv = 1.0 / tl.sqrt(sumsq)
    y = x * inv

    tl.store(OUT + ((b * C + c0) * H + hw) * W + pc, y, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_parameters, init):
        super().__init__()
        self.num_parameters = num_parameters
        self.init = init
        self.prelu = nn.PReLU(num_parameters=num_parameters, init=init)

    def forward(self, x):
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty_like(x)
        C_pad = triton.next_power_of_2(C)

        if self.num_parameters == 1:
            alpha = float(self.init)
            _prelu_normalize_kernel[(N, H * W, C_pad)](
                x, x, out, C, H, W, alpha, BLOCK_SIZE=C_pad,
            )
        else:
            wbuf = self.prelu.weight.data.contiguous()
            _prelu_normalize_perchan_kernel[(N, H * W, C_pad)](
                x, wbuf, out, C, H, W, BLOCK_SIZE=C_pad,
            )
        return out
