import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_kernel(
    x_ptr, out_ptr,
    C, H, W,
    BLOCK_SIZE: tl.constexpr,
):
    # Each program handles one row (i) of one matrix (b,c).
    pid = tl.program_id(0)
    b = pid // (C * H)
    rem = pid % (C * H)
    c = rem // H
    i = rem % H

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    base = x_ptr + ((b * C + c) * H + i) * W
    x = tl.load(base + offs, mask=mask, other=0.0)
    x = tl.maximum(x, 0.0)  # ReLU
    j = offs.to(tl.int32)
    keep = (j <= i) & mask  # tril keeps j <= i
    y = tl.where(keep, x, 0.0)

    o_base = out_ptr + ((b * C + c) * H + i) * W
    tl.store(o_base + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        ndim = x.dim()
        if ndim == 2:
            B, C, H, W = 1, 1, shape[0], shape[1]
        elif ndim == 3:
            B, C, H, W = 1, shape[0], shape[1], shape[2]
        else:
            B, C, H, W = shape[0], shape[1], shape[2], shape[3]

        x2 = x.reshape(B * C, H, W)
        out = torch.empty_like(x2)

        BLOCK_SIZE = triton.next_power_of_2(W)
        if BLOCK_SIZE < 16:
            BLOCK_SIZE = 16

        grid = (B * C * H,)
        _relu_tril_kernel[grid](x2, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)

        return out.reshape(shape)
