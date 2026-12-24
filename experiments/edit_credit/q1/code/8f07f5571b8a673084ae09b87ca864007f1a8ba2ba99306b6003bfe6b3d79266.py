import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr,
    idx_ptr,
    out_ptr,
    C,
    kH,
    kW,
    dil,
    pad,
    H,
    W,
    L,
    M,
    total,
    BLOCK: tl.constexpr,
):
    base = tl.program_id(0) * BLOCK
    nprog = tl.num_programs(0)
    step = nprog * BLOCK
    for start in range(base, total, step):
        n = start + tl.arange(0, BLOCK)
        mask = n < total
        b = n // (M * L)
        rem = n % (M * L)
        m = rem // L
        l = rem % L
        col = l // W
        row = l % W
        ch = m // (kH * kW)
        rem2 = m % (kH * kW)
        kh = rem2 // kW
        kw = rem2 % kW
        # index tensor is (B, M, 1); element [b, m, 0]
        idx = tl.load(idx_ptr + (b * M + m), mask=mask, other=0)
        gcol = idx // W
        grow = idx % W
        ih = (row - pad) + kh * dil
        iw = (col - pad) + kw * dil
        inside = (mask) & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        src = ((b * C + ch) * H + ih) * W + iw
        val = tl.load(x_ptr + src, mask=inside, other=0.0)
        tl.store(out_ptr + n, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super(ModelNew, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        B, C, H, W = x.shape
        k = self.kernel_size
        dil = self.dilation
        pad = self.padding
        L = (H + 2 * pad - dil * (k - 1)) * (W + 2 * pad - dil * (k - 1))
        M = C * k * k
        out = torch.empty((B, M, L), dtype=x.dtype, device=x.device)
        total = B * M * L
        BLOCK = 1024
        grid = (256,)
        _unfold_gather_kernel[grid](
            x, indices, out, C, k, k, dil, pad, H, W, L, M, total, BLOCK=BLOCK,
        )
        return out
