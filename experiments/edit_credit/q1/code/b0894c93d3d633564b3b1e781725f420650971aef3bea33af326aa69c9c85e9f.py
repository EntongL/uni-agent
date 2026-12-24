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
        # x_unfolded is [B, M, L]; indices is [B, M, L].
        b = n // (M * L)
        r = n % (M * L)
        m = r // L
        g = r % L
        idx = tl.load(idx_ptr + n, mask=mask, other=0)
        # m -> (c, kh, kw) in unfold order: c * (kH*kW) + kh * kW + kw
        c = m // (kH * kW)
        rem = m % (kH * kW)
        kh = rem // kW
        kw = rem % kW
        # idx -> (grid_h, grid_w) where grid columns = W, rows = L // W
        gcol = idx // W
        grow = idx % W
        ih = (grow - pad) + kh * dil
        iw = (gcol - pad) + kw * dil
        inside = mask & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
        src = ((b * C + c) * H + ih) * W + iw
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
        M = C * k * k
        L = indices.shape[2]
        out = torch.empty(indices.shape, dtype=x.dtype, device=x.device)
        total = B * M * L
        BLOCK = 256
        grid = (256,)
        _unfold_gather_kernel[grid](
            x, indices, out, C, k, k, dil, pad, H, W, L, M, total, BLOCK=BLOCK,
        )
        return out
