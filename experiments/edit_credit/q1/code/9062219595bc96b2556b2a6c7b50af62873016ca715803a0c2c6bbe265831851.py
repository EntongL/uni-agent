import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    C_H_W,  # C * H * W = stride_b
    H_W,    # H * W = stride_c
    W_,     # W = stride_h
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # offs is flattened over [B, H, W] output
    # b = offs // (H*W); hw = offs % (H*W); h = hw // W; w = hw % W
    HW = H * W
    b = offs // HW
    hw = offs % HW
    h = hw // W_
    w = hw % W_

    base = b * C_H_W + h * W_ + w  # offset of (b, c=0, h, w)

    c0 = tl.load(x_ptr + base + 0 * H_W, mask=mask, other=float('-inf'))
    c1 = tl.load(x_ptr + base + 1 * H_W, mask=mask, other=float('-inf'))
    c2 = tl.load(x_ptr + base + 2 * H_W, mask=mask, other=float('-inf'))

    # argmax over the C=3 values; torch.argmax returns first occurrence on tie
    # build candidate indices 0,1,2
    # max value and first index achieving it
    m01 = tl.maximum(c0, c1)
    # argmax of first two: index 0 if c0 >= c1 else 1
    idx01 = tl.where(c0 >= c1, 0.0, 1.0)
    # combine with c2
    best = tl.maximum(m01, c2)
    # final index: prefer earliest among ties
    # if c2 > best-of-01 -> 2 ; else idx01
    idx = tl.where(c2 > m01, 2.0, idx01)

    # sinc(idx) = sin(pi*idx)/(pi*idx), sinc(0)=1
    pi = 3.14159265358979323846
    v = pi * idx
    sinv = tl.sin(v)
    sinc = tl.where(idx == 0.0, 1.0, sinv / v)

    tl.store(out_ptr + offs, sinc, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, C, H, W = x.shape
        out_shape = (B, H, W)
        total = B * H * W
        out = torch.empty(out_shape, device=x.device, dtype=torch.float32)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)

        _argmax_sinc_kernel[grid](
            x, out,
            B, C, H, W,
            C * H * W,
            H * W,
            W,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
