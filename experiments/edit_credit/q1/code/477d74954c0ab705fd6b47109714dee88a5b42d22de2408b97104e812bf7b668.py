import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _prelu_normalize_kernel(
    X, P, OUT,
    N, C, HW,
    NUM_PROGS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # linear position over (b, hw): pos = b*HW + hw  (NCHW -> element(pos, c) = pos*W + c)
    pos = tl.program_id(0) * NUM_PROGS + tl.program_id(1)
    base = pos * HW  # contiguous HW block for this (b, hw)

    cvec = tl.arange(0, BLOCK_SIZE)
    cmask = cvec < C

    w = tl.load(P + cvec, mask=cmask, other=0.0)
    x = tl.load(X + base + cvec, mask=cmask)
    x = tl.where(x > 0, x, w * x)

    sumsq = tl.sum(x * x, axis=0)
    inv = 1.0 / tl.sqrt(sumsq)
    y = x * inv

    tl.store(OUT + base + cvec, y, mask=cmask)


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
        HW = H * W
        npos = N * HW

        # per-channel weight vector, zero-padded to C_pad
        if self.num_parameters == 1:
            wbuf = torch.full((C_pad,), float(self.init), device=x.device, dtype=x.dtype)
        else:
            wbuf = torch.zeros((C_pad,), device=x.device, dtype=x.dtype)
            wbuf[:C] = self.prelu.weight.data

        # deterministic 2D grid; each program reduces one (b, hw) across C channels.
        # no per-dim size exceeds 65535, no dynamic-stride loop.
        n1 = 1024
        n2 = (npos + n1 - 1) // n1
        grid = (n1, n2)

        _prelu_normalize_kernel[grid](
            x, wbuf, out, N, C, HW,
            NUM_PROGS=n1,
            BLOCK_SIZE=C_pad,
        )
        return out
