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
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = N * Ck * OUT_L
    for start in range(pid * BLOCK, total, nprog * BLOCK):
        n = tl.arange(0, BLOCK)
        t = start + n
        valid = t < total
        g = t // OUT_L
        k = t % OUT_L
        b = g // Ck
        oc = g % Ck
        ci = oc // Ck
        kk = oc % Ck
        ki = kk // ksz
        kq = kk % ksz
        l = idx_ptr + (b * Ck + kk) * OUT_L + k
        idx = tl.load(l, mask=valid, other=0)
        src_h = (idx // Lp) * dil + ki * dil - pad
        src_w = (idx % Lp) * dil + kq * dil - pad
        src_ok = (src_h >= 0) & (src_h < H) & (src_w >= 0) & (src_w < W)
        vals = tl.load(
            x_ptr + ((b * C + ci) * H + src_h) * W + src_w,
            mask=valid & src_ok,
            other=0.0,
        )
        tl.store(out_ptr + t, vals, mask=valid)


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
        BLOCK = 256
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
