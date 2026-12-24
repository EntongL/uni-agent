import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_addcmul_kernel(
    X, W, OUT,
    B, C, H, Wd,
    pw, ph,
    VALUE,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * (H + 2 * ph) * (Wd + 2 * pw)
    mask = offs < total

    # decompose flat output index (i, j, k, l) in row-major order
    Wout = Wd + 2 * pw
    Cout = H + 2 * ph
    l = offs % Wout
    tmp = offs // Wout
    k = tmp % Cout
    tmp = tmp // Cout
    j = tmp % C
    i = tmp // C

    # unpad coordinates in source x
    si = i
    sj = j
    sk = k - ph
    sl = l - pw
    in_bounds = (sk >= 0) & (sk < H) & (sl >= 0) & (sl < Wd)

    sx = si * (C * H * Wd) + sj * (H * Wd) + sk * Wd + sl
    x = tl.load(X + sx, mask=mask & in_bounds, other=VALUE)

    w = tl.load(W + offs, mask=mask, other=0.0)

    # addcmul(padded, weight, padded) = padded + weight * padded
    out = x + w * x
    tl.store(OUT + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, pad_height, value, input_shape, weight_shape):
        super().__init__()
        self.pad_width = pad_width
        self.pad_height = pad_height
        self.value = value
        self.weight = nn.Parameter(torch.randn(weight_shape))
        self._input_shape = tuple(input_shape)

    def forward(self, x):
        B, C, H, Wd = x.shape
        pw = self.pad_width
        ph = self.pad_height
        Cout = H + 2 * ph
        Wout = Wd + 2 * pw
        total = B * C * Cout * Wout

        out = torch.empty((B, C, Cout, Wout), device=x.device, dtype=x.dtype)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_addcmul_kernel[grid](
            x, self.weight, out,
            B, C, H, Wd,
            pw, ph,
            self.value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
