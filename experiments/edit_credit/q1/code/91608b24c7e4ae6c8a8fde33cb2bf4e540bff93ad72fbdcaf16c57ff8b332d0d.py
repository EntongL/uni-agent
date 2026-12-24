import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(X, Y, B, C, H, W, Hout, Wout,
                           BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total_out = B * C * Hout * Wout
    mask = offs < total_out

    # decode flattened output index -> (b, c, i, j)
    j = offs % Wout
    ti = offs // Wout
    i = ti % Hout
    bc = ti // Hout
    c = bc % C
    b = bc // C

    # input base offset for this (b, c) plane
    base = ((b * C + c) * H) * W
    h0 = 2 * i
    w0 = 2 * j

    v00 = tl.load(X + base + h0 * W + w0, mask=mask, other=0.0)
    v01 = tl.load(X + base + h0 * W + (w0 + 1), mask=mask, other=0.0)
    v10 = tl.load(X + base + (h0 + 1) * W + w0, mask=mask, other=0.0)
    v11 = tl.load(X + base + (h0 + 1) * W + (w0 + 1), mask=mask, other=0.0)

    # ReLU
    v00 = tl.maximum(v00, 0.0)
    v01 = tl.maximum(v01, 0.0)
    v10 = tl.maximum(v10, 0.0)
    v11 = tl.maximum(v11, 0.0)

    # average over the 2x2 block
    res = (v00 + v01 + v10 + v11) * 0.25

    # output index for this (b, c, i, j)
    yidx = ((b * C + c) * Hout + i) * Wout + j
    tl.store(Y + yidx, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        Hout = H // 2
        Wout = W // 2
        y = torch.empty((B, C, Hout, Wout), device=x.device, dtype=x.dtype)

        total_out = B * C * Hout * Wout
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        _relu_avgpool2d_kernel[grid](
            x, y, B, C, H, W, Hout, Wout,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return y
