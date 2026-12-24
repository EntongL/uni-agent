import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_softmax_kernel(X, Y,
                         C, HW, NROWS,
                         BLOCK_C: tl.constexpr, TILE: tl.constexpr):
    # Persistent 256-program grid (KernelGYM idiom).  Each program strides over
    # rows via tl.num_programs(0); per row it computes tanh (mask-free, from
    # exp) and reduces the dim-1 (C) softmax online over HW tiles, keeping only
    # a small [BLOCK_C, TILE] block live (no -inf path, no large 2D buffer).
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    c_off = tl.arange(0, BLOCK_C)
    hw_off = tl.arange(0, TILE)
    hw_mask = hw_off < HW
    c_stride = HW

    for r in range(pid, NROWS, nprog):
        base = r * C * HW
        m = tl.full((BLOCK_C,), float('-inf'), tl.float32)
        s = tl.zeros((BLOCK_C,), tl.float32)

        for start in range(0, HW, TILE):
            h = start + hw_off
            a = base + c_off[:, None] * c_stride + h[None, :]
            x = tl.load(X + a, mask=hw_mask[None, :], other=0.0)
            ev = tl.exp(x)
            eiv = tl.exp(-x)
            t = (ev - eiv) / (ev + eiv)
            m = tl.maximum(m, tl.max(t, axis=1))

        for start in range(0, HW, TILE):
            h = start + hw_off
            a = base + c_off[:, None] * c_stride + h[None, :]
            x = tl.load(X + a, mask=hw_mask[None, :], other=0.0)
            ev = tl.exp(x)
            eiv = tl.exp(-x)
            t = (ev - eiv) / (ev + eiv)
            s += tl.sum(tl.exp(t - m[:, None]), axis=1)

        for start in range(0, HW, TILE):
            h = start + hw_off
            a = base + c_off[:, None] * c_stride + h[None, :]
            x = tl.load(X + a, mask=hw_mask[None, :], other=0.0)
            ev = tl.exp(x)
            eiv = tl.exp(-x)
            t = (ev - eiv) / (ev + eiv)
            tl.store(Y + a, tl.exp(t - m[:, None]) / s[:, None], mask=hw_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        y = torch.empty_like(x)

        HW = H * W
        NROWS = N * HW
        BLOCK_C = triton.next_power_of_2(C)
        TILE = 1024
        nprog = min(256, NROWS)

        _tanh_softmax_kernel[(nprog,)](x, y, C, HW, NROWS,
                                       BLOCK_C=BLOCK_C, TILE=TILE,
                                       num_warps=4)
        return y
