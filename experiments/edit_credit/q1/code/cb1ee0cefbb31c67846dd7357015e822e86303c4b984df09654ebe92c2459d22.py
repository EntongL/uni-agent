import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    O_H, O_W,
    dil_h, dil_w,
    pad_h, pad_w,
    st_h, st_w,
):
    pid_o = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_b = tl.program_id(2)

    oh = pid_o // O_W
    ow = pid_o % O_W
    top = oh * st_h - pad_h
    left = ow * st_w - pad_w

    base = (pid_b * C + pid_c) * H * W

    prod = 1.0
    for rr in tl.static_range(3):
        for cc in tl.static_range(3):
            r = top + rr * dil_h
            c = left + cc * dil_w
            v = tl.load(x_ptr + base + (r * H + c) * W,
                        mask=(r >= 0) & (r < H) & (c >= 0) & (c < W), other=1.0)
            prod = prod * v

    out_idx = (((pid_b * C + pid_c) * O_H + oh) * O_W + ow)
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
    grid = (o_h * o_w, C, B)
    _unfold_prod_kernel[grid](
        x, out, B, C, H, W, o_h, o_w, dh, dw, ph, pw, sh, sw,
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
