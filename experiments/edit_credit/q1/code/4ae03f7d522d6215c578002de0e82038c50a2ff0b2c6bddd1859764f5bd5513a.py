import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _im2col_kernel(
    x_ptr,
    out_ptr,
    B,
    C,
    H,
    W,
    M,
    N,
    kh,
    kw,
    dh,
    dw,
    ph,
    pw,
    sh,
    sw,
    BLK_T: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    tvec = tl.arange(0, BLK_T)
    lm = tvec < M
    i = tvec // M
    j = tvec - i * M
    acc = tl.full([BLK_T], 1.0, tl.float32)
    for a in tl.static_range(kh):
        r = i * sh + (a * dh) - ph
        for bb in tl.static_range(kw):
            s = j * sw + (bb * dw) - pw
            mm = lm & (r >= 0) & (r < H) & (s >= 0) & (s < W)
            v = tl.load(x_ptr + (b * H + r) * W + s, mask=mm, other=1.0)
            t = tl.sum(v.to(tl.float32))
            acc = acc * t.to(tl.float32)
    off = (b * C + c) * M + tvec
    tl.store(out_ptr + off, acc.to(out_ptr.dtype.element_ty), mask=lm)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kernel_size
        dh, dw = self.dilation
        ph, pw = self.padding
        sh, sw = self.stride
        M = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        N = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        L = M * N
        out = torch.empty((B, C, L), device=x.device, dtype=x.dtype)
        BLK_T = triton.next_power_of_2(max(1, M))
        _im2col_kernel[(B, C)](
            x, out, B, C, H, W, M, N, kh, kw, dh, dw, ph, pw, sh, sw, BLK_T=BLK_T,
        )
        return out
