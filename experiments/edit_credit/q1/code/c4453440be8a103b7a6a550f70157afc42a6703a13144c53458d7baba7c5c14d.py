import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_min_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    kh, kw,
    dh, dw,
    ph, pw,
    sh, sw,
    OH, OW,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = B * OH * OW

    kh_idx = tl.arange(0, TILE)
    kw_idx = tl.arange(0, TILE)
    c_idx = tl.arange(0, TILE)

    kh_off = kh_idx * dh
    kw_off = kw_idx * dw
    c_off = c_idx

    in_kh = kh_idx < kh
    in_kw = kw_idx < kw
    in_c = c_idx < C

    col_idx = c_off[:, None, None] * (kh * kw) + kh_idx[None, :, None] * kw + kw_idx[None, None, :]
    valid_col = in_c[:, None, None] & in_kh[None, :, None] & in_kw[None, None, :]

    for it in tl.range(pid, total, npg):
        b = it // (OH * OW)
        r = it % (OH * OW)
        oh = r // OW
        ow = r % OW

        top = oh * sh - ph
        left = ow * sw - pw

        src_row = top + kh_off[None, :, None]
        src_col = left + kw_off[None, None, :]
        src_c = c_off[:, None, None]

        valid_src = (src_row >= 0) & (src_row < H) & (src_col >= 0) & (src_col < W) & valid_col

        base = x_ptr + b * (C * H * W) + top + left
        ptrs = base + src_c * (H * W) + src_row * W + src_col

        mask = valid_src & valid_col
        val = tl.load(ptrs, mask=mask, other=float("inf"))

        m = tl.min(val, axis=2)  # (TILE_c, TILE_kh)
        m = tl.min(m, axis=1)    # (TILE_c,)
        m = tl.min(m, axis=0)    # scalar

        optr = out_ptr + it
        tl.store(optr, m)


class ModelNew(nn.Module):
    def __init__(self, kernel_size, dilation, padding, stride):
        super().__init__()
        self.kh = int(kernel_size[0])
        self.kw = int(kernel_size[1])
        self.dh = int(dilation[0])
        self.dw = int(dilation[1])
        self.ph = int(padding[0])
        self.pw = int(padding[1])
        self.sh = int(stride[0])
        self.sw = int(stride[1])

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        dh, dw = self.dh, self.dw
        ph, pw = self.ph, self.pw
        sh, sw = self.sh, self.sw

        OH = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
        OW = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1

        out = torch.empty((B, OH * OW), device=x.device, dtype=x.dtype)

        TILE = max(C, kh, kw)
        total = B * OH * OW
        grid = (min(256, total),)
        _unfold_min_kernel[grid](
            x, out,
            B, C, H, W,
            kh, kw,
            dh, dw,
            ph, pw,
            sh, sw,
            OH, OW,
            TILE=TILE,
        )
        return out
