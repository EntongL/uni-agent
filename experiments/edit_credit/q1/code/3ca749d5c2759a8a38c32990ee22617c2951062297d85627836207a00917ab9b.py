import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr,
    out_ptr,
    B,
    C,
    H,
    W,
    kh,
    kw,
    dh,
    dw,
    ph,
    pw,
    M,
    N,
    L,
    BLK: tl.constexpr,
):
    b = tl.program_id(0)
    k = tl.program_id(1)
    c9 = tl.program_id(2)
    kk = c9 % (kh * kw)
    i = kk // kw
    j = kk - i * kw
    i0 = i * dh
    j0 = j * dw
    base = b * (C * H * W) + k * (H * W)
    for p0 in tl.static_range(0, M, BLK):
        for q0 in tl.static_range(0, N, BLK):
            for t in tl.static_range(0, kh):
                r = i0 + t * dh
                for u in tl.static_range(0, kw):
                    s = j0 + u * dw
                    rr = r - ph
                    ss = s - pw
                    ok = (rr >= 0) & (rr < H) & (ss >= 0) & (ss < W)
                    v = tl.load(x_ptr + base + rr * W + ss, mask=ok, other=1.0)
                    prodv = tl.sum(tl.where(ok, v, 1.0))
                    tl.store(out_ptr + b * (C * kh * kw * L) + c9 * L + p0 + q0, prodv.to(out_ptr.dtype.element_ty))


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kernel_size = tuple(kernel_size)
        self.dilation = tuple(dilation)
        self.padding = tuple(padding)
        self.stride = tuple(stride)

    def forward(self, x):
        if not x.is_cuda:
            return F.unfold(x, self.kernel_size, self.stride, self.padding, self.dilation).prod(dim=1)

        B, C, H, W = x.shape
        kh, kw = self.kernel_size
        dh, dw = self.dilation
        ph, pw = self.padding
        sh, sw = self.stride
        M = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        N = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
        L = M * N
        C9 = C * kh * kw
        out = torch.empty((B, C9, L), device=x.device, dtype=x.dtype)
        BLK = 16
        grid = (B, C, kh * kw)
        _unfold_prod_kernel[grid](
            x, out, B, C, H, W, kh, kw, dh, dw, ph, pw, M, N, L,
            BLK=BLK,
        )
        return out
