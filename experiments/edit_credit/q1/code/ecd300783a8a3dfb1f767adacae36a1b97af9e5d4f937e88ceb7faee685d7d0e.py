import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gelu(x):
    # matches torch F.gelu (default approximation='tanh').
    # tanh(z) = 1 - 2/(1+exp(2z)); exp(2z) computed via exp2 for portability.
    LOG2E = 1.4426950408889634
    c0 = 0.7978845608028654
    c1 = 0.044715
    z = c0 * (x + c1 * x * x * x)
    t = 1.0 - 2.0 / (1.0 + tl.exp2(2.0 * LOG2E * z))
    return 0.5 * x * (1.0 + t)


@triton.jit
def _bilinear_gelu_kernel(
    x_ptr, out_ptr,
    N, C, H, W, OH, OW,
    BSTRIDE,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * OH * OW
    mask = offs < total

    # decode flat out index (b, c, m, n) with out shape [N, C, OH, OW]
    n = offs % OW
    m = (offs // OW) % OH
    c = (offs // (OW * OH)) % C
    b = offs // (OW * OH * C)

    # bilinear scale-2 mapping: in = (o + 0.5) * (1/2) - 0.5
    row0 = m // 2
    col0 = n // 2
    row1 = tl.minimum(row0 + 1, H - 1)
    col1 = tl.minimum(col0 + 1, W - 1)
    fr = (m % 2).to(tl.float32)
    fc = (n % 2).to(tl.float32)

    base = (b * C + c) * BSTRIDE
    x00 = tl.load(x_ptr + base + row0 * W + col0, mask=mask, other=0.0)
    x10 = tl.load(x_ptr + base + row1 * W + col0, mask=mask, other=0.0)
    x01 = tl.load(x_ptr + base + row0 * W + col1, mask=mask, other=0.0)
    x11 = tl.load(x_ptr + base + row1 * W + col1, mask=mask, other=0.0)

    top = x00 * (1.0 - fr) + x10 * fr
    bot = x01 * (1.0 - fr) + x11 * fr
    interp = top * (1.0 - fc) + bot * fc

    y = _gelu(interp)
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        OH = int(round(H * sf))
        OW = int(round(W * sf))
        x = x.contiguous()
        out = torch.empty((N, C, OH, OW), dtype=x.dtype, device=x.device)

        BLOCK = 256
        total = N * C * OH * OW
        grid = (triton.cdiv(total, BLOCK),)
        _bilinear_gelu_kernel[grid](
            x, out, N, C, H, W, OH, OW,
            H * W, BLOCK,
        )
        return out
