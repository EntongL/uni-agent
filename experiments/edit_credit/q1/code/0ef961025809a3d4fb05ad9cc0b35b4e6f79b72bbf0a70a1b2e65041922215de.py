import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         C, HW,
                         BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    # one program per (n) row; block is [BLOCK_C, BLOCK_HW].  The dim-1 (C) row
    # of each hw position is reduced over C.  tanh is computed mask-free from
    # exp (no device tanh op, no -inf path).  BLOCK_HW is chosen by the host so
    # the in-loop 2D block fits the NPU local-buffer limit (single load pass).
    row = tl.program_id(0)

    c_off = tl.arange(0, BLOCK_C)
    hw_off = tl.arange(0, BLOCK_HW)
    off = c_off[:, None] * HW + hw_off[None, :]
    addr = row * C * HW + off
    mask = (c_off[:, None] < C) & (hw_off[None, :] < HW)

    t = tl.zeros((BLOCK_C, BLOCK_HW), tl.float32)
    for start in range(0, HW, BLOCK_HW):
        x = tl.load(X + addr + start, mask=mask, other=0.0)
        ev = tl.exp(x)
        eiv = tl.exp(-x)
        t = ev - eiv
        d = ev + eiv
        tl.store(Y + addr + start, t / d, mask=mask)

    # softmax over C (axis 0)
    m = tl.max(t, axis=0)
    e = tl.exp(t - m)
    denom = tl.sum(e, axis=0)
    out = e / denom
    tl.store(Y + addr, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        y = torch.empty_like(x)

        HW = H * W
        BLOCK_C = triton.next_power_of_2(C)
        # largest power-of-two BLOCK_HW (>=16) keeping BLOCK_C*BLOCK_HW within
        # the NPU local-buffer element limit (single in-loop 2D load).
        BLOCK_HW = 16
        while (BLOCK_C * (BLOCK_HW * 2)) <= 32768 and (BLOCK_HW * 2) <= HW:
            BLOCK_HW *= 2

        _tanh_softmax_kernel[(N,)](x, y, C, HW,
                                   BLOCK_C=BLOCK_C, BLOCK_HW=BLOCK_HW,
                                   num_warps=4)
        return y
