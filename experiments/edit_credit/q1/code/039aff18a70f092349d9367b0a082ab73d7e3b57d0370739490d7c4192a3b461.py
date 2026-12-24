import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(
    X_ptr,
    Out_ptr,
    H,
    W,
    HW,
    HW_BLOCK,
    sB,
    sC,
    sH,
    sW,
    NW: tl.constexpr,
    HW_ITERS: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hw = tl.program_id(1)

    b = pid_b
    hw0 = pid_hw * HW_BLOCK
    hw1 = hw0 + HW_BLOCK

    # Base pointer to x[b, 0, 0, 0].
    base = X_ptr + b * sB
    off_c = sC

    voffs = tl.arange(0, NW)

    for i in tl.static_range(HW_ITERS):
        offs = hw0 + i * NW + voffs
        m1 = offs < hw1

        r = offs // W
        c = offs % W
        h = r * sH + c * sW

        c0 = tl.load(base + 0 * off_c + h, mask=m1, other=float("-inf"))
        c1 = tl.load(base + 1 * off_c + h, mask=m1, other=float("-inf"))
        c2 = tl.load(base + 2 * off_c + h, mask=m1, other=float("-inf"))

        s0 = c0 / (1.0 + tl.exp(-c0))
        s1 = c1 / (1.0 + tl.exp(-c1))
        s2 = c2 / (1.0 + tl.exp(-c2))

        best = tl.where(s1 > s0, 1, 0)
        best = tl.where(s2 > tl.maximum(s0, s1), 2, best)

        tl.store(Out_ptr + b * HW + offs, best, mask=m1)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        B, C, H, W = x.shape
        HW = H * W
        out = torch.empty((B, H, W), dtype=torch.int64, device=x.device)

        # Vector width -> number of unrolled HW iterations per program.
        if HW >= 512:
            NW = 64
        elif HW >= 256:
            NW = 32
        elif HW >= 128:
            NW = 16
        elif HW >= 64:
            NW = 8
        else:
            NW = 4

        HW_ITERS = (NW + 1) // 2          # 16, 8, 4, 2, 1
        HW_BLOCK = HW_ITERS * NW

        n_blocks = (HW + HW_BLOCK - 1) // HW_BLOCK
        while B * n_blocks > 65535 and HW_BLOCK < HW:
            HW_BLOCK *= 2
            n_blocks = (HW + HW_BLOCK - 1) // HW_BLOCK

        grid = (B, n_blocks)
        _silu_argmax_kernel[grid](
            x, out,
            H, W, HW, HW_BLOCK,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            NW=NW, HW_ITERS=HW_ITERS,
        )
        return out
