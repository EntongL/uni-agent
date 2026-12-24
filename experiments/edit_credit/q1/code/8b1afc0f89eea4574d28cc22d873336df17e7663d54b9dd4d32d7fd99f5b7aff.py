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
    nprog = tl.num_programs(0)
    for base in range(tl.program_id(0) * BLOCK, N * Ck, nprog * BLOCK):
        oc = base // OUT_L
        r = base % OUT_L
        b = oc // Ck
        cc = oc % Ck
        k = r + tl.arange(0, BLOCK)
        valid = k < OUT_L
        idx = tl.load(idx_ptr + oc * OUT_L + k, mask=valid, other=0)
        src_h = (idx // Lp) * dil + cc * dil - pad
        src_w = (idx % Lp) * dil - pad
        src_off = ((b * C + 0) * H + src_h) * W + src_w
        src_ok = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
        vals = tl.load(x_ptr + src_off, mask=valid & src_ok, other=0.0)
        tl.store(out_ptr + oc * OUT_L + k, vals, mask=valid)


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
        out_l = indices.shape[2]
        out = torch.empty((N * Ck * out_l,), device=x.device, dtype=x.dtype)
        BLOCK = 64
        grid = (256,)
        _unfold_gather_kernel[grid](
            x, indices, out,
            N, C, H, W,
            ksz, dil, pad,
            L, Lp, Ck,
            out_l,
            BLOCK=BLOCK,
        )
        return out
