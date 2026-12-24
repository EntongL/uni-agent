import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kh, kw,
    dh, dw,
    ph, pw,
    sh, sw,
    Ho, Wo,
    WO_P2: tl.constexpr,
    KW_P2: tl.constexpr,
    C_i: tl.constexpr,
    KH_i: tl.constexpr,
    KW_i: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)

    w_idx = tl.arange(0, WO_P2)
    j_idx = tl.arange(0, KW_P2)

    bh = pid_h * sh - ph

    acc = tl.zeros((WO_P2,), dtype=x_ptr.dtype.element_ty)
    first = True

    for c in tl.static_range(C_i):
        for i in tl.static_range(KH_i):
            hi = bh + i * dh
            iw = w_idx[:, None] * sw - pw + j_idx[None, :] * dw
            row_ok = (hi >= 0) & (hi < H)
            iw_ok = (iw >= 0) & (iw < W)
            mask = row_ok & iw_ok
            ptrs = x_ptr + (pid_n * C + c) * H * W + hi * W + iw
            vals = tl.load(ptrs, mask=mask, other=1.0)
            p = tl.prod(vals, axis=1)
            if first:
                acc = p
                first = False
            else:
                acc = acc * p

    i0 = bh
    i1 = bh + (KH_i - 1) * dh
    wmin = w_idx * sw - pw
    wmax = w_idx * sw - pw + (KW_i - 1) * dw
    valid = (i0 >= 0) & (i1 < H) & (wmin >= 0) & (wmax < W)

    res = tl.where(valid, acc, 0.0)

    out_idx = pid_h * Wo + w_idx
    out_ptrs = out_ptr + pid_n * (Ho * Wo) + out_idx
    store_mask = w_idx < Wo
    tl.store(out_ptrs, res, mask=store_mask)


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kh, self.kw = int(kernel_size[0]), int(kernel_size[1])
        self.dh, self.dw = int(dilation[0]), int(dilation[1])
        self.ph, self.pw = int(padding[0]), int(padding[1])
        self.sh, self.sw = int(stride[0]), int(stride[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        dh, dw = self.dh, self.dw
        ph, pw = self.ph, self.pw
        sh, sw = self.sh, self.sw

        Ho = (H + 2 * ph - (kh - 1) * dh - 1) // sh + 1
        Wo = (W + 2 * pw - (kw - 1) * dw - 1) // sw + 1

        out = torch.empty((N, Ho * Wo), dtype=x.dtype, device=x.device)

        wo_p2 = _next_pow2(Wo)
        kw_p2 = _next_pow2(kw)

        grid = (N, Ho)
        _unfold_prod_kernel[grid](
            x, out,
            N, C, H, W,
            kh, kw,
            dh, dw,
            ph, pw,
            sh, sw,
            Ho, Wo,
            wo_p2, kw_p2,
            C_i=C, KH_i=kh, KW_i=kw,
        )
        return out
