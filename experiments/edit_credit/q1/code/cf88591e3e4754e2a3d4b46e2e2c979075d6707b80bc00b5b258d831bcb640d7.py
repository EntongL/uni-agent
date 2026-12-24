import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_avgpool2d_kernel(
    x_ptr,
    out_ptr,
    C, H, W,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    oH = H // 2
    oW = W // 2
    HOHW = oH * oW
    COHW = C * HOHW
    HW = H * W

    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offs < total

    # Decompose flat out index offs over (N, C, oH, oW) contiguous.
    n = offs // COHW
    r = offs % COHW
    c = r // HOHW
    r2 = r % HOHW
    oh = r2 // oW
    ow = r2 % oW

    inH = 2 * oh
    inW = 2 * ow

    base = n * (C * HW) + c * HW
    col = inW + tl.arange(0, 2)  # {inW, inW+1}
    row = inH + tl.arange(0, 2)  # {inH, inH+1}

    # Load 2x2 block per element: gather via explicit 4 loads is simpler & safe.
    i00 = base + inH * W + inW
    i01 = base + inH * W + (inW + 1)
    i10 = base + (inH + 1) * W + inW
    i11 = base + (inH + 1) * W + (inW + 1)

    v00 = tl.load(x_ptr + i00, mask=valid, other=0.0)
    v01 = tl.load(x_ptr + i01, mask=valid, other=0.0)
    v10 = tl.load(x_ptr + i10, mask=valid, other=0.0)
    v11 = tl.load(x_ptr + i11, mask=valid, other=0.0)

    v00 = tl.maximum(v00, 0.0)
    v01 = tl.maximum(v01, 0.0)
    v10 = tl.maximum(v10, 0.0)
    v11 = tl.maximum(v11, 0.0)

    res = (v00 + v01 + v10 + v11) * 0.25

    tl.store(out_ptr + offs, res, mask=valid)


def _relu_avgpool_forward(x):
    x = x.contiguous()
    N, C, H, W = x.shape
    oH = H // 2
    oW = W // 2
    out = torch.empty((N, C, oH, oW), dtype=x.dtype, device=x.device)
    total = N * C * oH * oW
    if total <= 0:
        return out
    BLOCK_SIZE = 64
    grid = (triton.cdiv(total, BLOCK_SIZE),)
    _relu_avgpool2d_kernel[grid](x, out, C, H, W, total, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return _relu_avgpool_forward(x)
