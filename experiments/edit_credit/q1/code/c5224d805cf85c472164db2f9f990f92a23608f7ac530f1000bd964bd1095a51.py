import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril4_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    S0,
    S1,
    S2,
    B,
    C,
    BLK_B: tl.constexpr,
    BLK_C: tl.constexpr,
    BLK_H: tl.constexpr,
    BLK_W: tl.constexpr,
):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    ph = tl.program_id(2)
    pw = tl.program_id(3)

    b0 = pb * BLK_B
    c0 = pc * BLK_C
    h0 = ph * BLK_H
    w0 = pw * BLK_W

    b = b0 + tl.arange(0, BLK_B)
    c = c0 + tl.arange(0, BLK_C)
    h = h0 + tl.arange(0, BLK_H)
    w = w0 + tl.arange(0, BLK_W)

    lin = ((b[:, None, None, None] * C + c[None, :, None, None]) * N +
           h[None, None, :, None] * M + w[None, None, None, :])

    mask = (b[:, None, None, None] < B) & (c[None, :, None, None] < C) & \
           (h[None, None, :, None] < N) & (w[None, None, None, :] < M)

    x = tl.load(x_ptr + lin, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)
    keep = h[None, None, :, None] >= w[None, None, None, :]
    x = tl.where(keep, x, 0.0)
    tl.store(out_ptr + lin, x, mask=mask)


def _relu_tril(x: torch.Tensor) -> torch.Tensor:
    B, C, H, W = x.shape
    x4 = x.contiguous()
    out = torch.empty_like(x4)
    BLK = 32
    grid = (
        triton.cdiv(B, BLK),
        triton.cdiv(C, BLK),
        triton.cdiv(H, BLK),
        triton.cdiv(W, BLK),
    )
    _relu_tril4_kernel[grid](
        x4, out,
        H, W,
        x4.stride(0), x4.stride(1), x4.stride(2),
        B, C,
        BLK_B=BLK, BLK_C=BLK, BLK_H=BLK, BLK_W=BLK,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _relu_tril(x)
