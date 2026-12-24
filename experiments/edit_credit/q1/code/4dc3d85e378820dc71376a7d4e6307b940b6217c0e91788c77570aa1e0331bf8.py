import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    O_H, O_W,
    NBCH, NPOS,
    dil_h, dil_w,
    pad_h, pad_w,
    st_h, st_w,
):
    pid = tl.program_id(0)
    NT = tl.num_programs(0)
    stride_tile = tl.cdiv(NPOS, NT)

    top_base = -pad_h
    left_base = -pad_w

    start = pid * stride_tile
    end = start + stride_tile
    for k in range(start, end):
        t = k // O_W
        ow = k % O_W
        bc = t // O_H
        oh = t % O_H

        b = bc // C
        c = bc % C
        base2 = (b * C + c) * H * W

        top = top_base + oh * st_h
        left = left_base + ow * st_w

        prod = 1.0
        for rr in tl.static_range(3):
            r = top + rr * dil_h
            for cc in tl.static_range(3):
                co = left + cc * dil_w
                v = tl.load(x_ptr + base2 + (r * H + co) * W,
                            mask=(r >= 0) & (r < H) & (co >= 0) & (co < W), other=1.0)
                prod = prod * v

        out_idx = (bc * O_H + oh) * O_W + ow
        tl.store(out_ptr + out_idx, prod)


def _unfold_prod_triton(x, kernel_size, dilation, padding, stride):
    B, C, H, W = x.shape
    kh, kw = kernel_size
    dh, dw = dilation
    ph, pw = padding
    sh, sw = stride
    o_h = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    o_w = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    out = torch.empty((B, C, o_h, o_w), device=x.device, dtype=x.dtype)

    nbch = B * C
    npos = nbch * o_h * o_w
    grid = (256,)
    _unfold_prod_kernel[grid](
        x, out, B, C, H, W, o_h, o_w, nbch, npos,
        dh, dw, ph, pw, sh, sw,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, kernel_size: tuple, dilation: tuple, padding: tuple, stride: tuple):
        super().__init__()
        self.kh, self.kw = kernel_size
        self.dh, self.dw = dilation
        self.ph, self.pw = padding
        self.sh, self.sw = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        return _unfold_prod_triton(x, (self.kh, self.kw), (self.dh, self.dw), (self.ph, self.pw), (self.sh, self.sw))
