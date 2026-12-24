import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_gather_kernel(
    x_ptr, idx_ptr, out_ptr,
    N, C, H, W,
    ksz, dil, pad,
    L, Lp, Ck,
    OUT_L,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    oc = tl.program_id(1)
    l = tl.program_id(2)
    cols = l * OUT_L + tl.arange(0, BLOCK)
    cols = tl.max_contiguous(tl.multiple_of(cols, BLOCK), BLOCK)
    mask = cols < L
    ci = oc // Ck
    kk = oc % Ck
    ki = kk // ksz
    kq = kk % ksz
    src_h = (l // Lp) * dil + ki * dil - pad
    src_w = (l % Lp) * dil + kq * dil - pad
    src_off = (((b * C + ci) * H + src_h) * W + src_w)
    vals = tl.load(
        x_ptr + src_off,
        mask=(mask & (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)),
        other=0.0,
    )
    idx = tl.load(idx_ptr + (b * Ck + kk) * OUT_L + cols, mask=mask, other=0)
    gathered = tl.where(idx == l, vals, 0.0)
    tl.store(out_ptr + (b * Ck + kk) * L + l, gathered, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size, dilation, padding, unfold_shape):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.padding = padding
        self.unfold_shape = unfold_shape

    def forward(self, x, indices):
        N, C, H, W = x.shape
        ksz = self.kernel_size
        dil = self.dilation
        pad = self.padding
        L = H + 2 * pad - dil * (ksz - 1)
        Lp = W + 2 * pad - dil * (ksz - 1)
        Ck = C * ksz * ksz
        out = torch.empty((N, Ck, L), device=x.device, dtype=x.dtype)
        out_l = indices.shape[2]
        BLOCK = 64
        grid = (N, Ck, L)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W,
            ksz, dil, pad,
            L, Lp, Ck,
            out_l,
            BLOCK=BLOCK,
        )
        return out
