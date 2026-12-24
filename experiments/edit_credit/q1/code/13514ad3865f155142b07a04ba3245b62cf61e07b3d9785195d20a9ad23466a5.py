import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool_matmul_kernel(X, OUT,
                           H, W, HW, C,
                           BLOCK_H: tl.constexpr,
                           BLOCK_W: tl.constexpr,
                           BLOCK_C: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    ch = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = ch < C

    # base pointer per (channel, h, w) tile:  (C, H, W)
    xptr = (X + (pid_n * C + ch[:, None, None]) * HW
            + tl.arange(0, BLOCK_H)[None, :, None] * W
            + tl.arange(0, BLOCK_W)[None, None, :])
    hmask = tl.arange(0, BLOCK_H)[None, :, None] < H
    wmask = tl.arange(0, BLOCK_W)[None, None, :] < W

    total = tl.zeros((BLOCK_C, BLOCK_H, BLOCK_W), dtype=X.dtype.element_ty)
    for h_start in range(0, H, BLOCK_H):
        for w_start in range(0, W, BLOCK_W):
            tile = tl.load(xptr + h_start * W + w_start,
                           mask=(h_start + tl.arange(0, BLOCK_H)[None, :, None] < H)
                                & (w_start + tl.arange(0, BLOCK_W)[None, None, :] < W),
                           other=0.0)
            total += tile

    means = tl.sum(total, axis=(1, 2)).to(tl.float32) / (H * W)

    optr = OUT + pid_n * C * C + ch * C
    for j in range(C):
        val = tl.sum(means[:, None] * means[None, :], axis=0)
        tl.store(optr + j, val, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        out = torch.empty((N, C, C), dtype=x.dtype, device=x.device)
        HW = H * W
        BLOCK_H = min(32, max(1, triton.next_power_of_2(H)))
        BLOCK_W = min(32, max(1, triton.next_power_of_2(W)))
        BLOCK_C = min(32, max(1, triton.next_power_of_2(C)))
        grid = (N, triton.cdiv(C, BLOCK_C))
        _avgpool_matmul_kernel[grid](
            x, out, H, W, HW, C,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
        )
        return out
