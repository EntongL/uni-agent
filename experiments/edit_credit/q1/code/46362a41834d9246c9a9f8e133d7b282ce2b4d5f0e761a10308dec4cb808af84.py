import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_prod_kernel(
    x_ptr, out_ptr,
    C, H, W,
    O_H, O_W,
    O_HWO, O_BC,
    dil_h, dil_w,
    pad_h, pad_w,
    st_h, st_w,
):
    # Per-(b,c) 3x3 window product of the unfolded input, written to a
    # [B, C, O_H, O_W] output.  One linear index covers one (b, c, oh, ow)
    # output cell: idx = (b * C + c) * O_HWO + oh * O_W + ow.  Each program
    # strides by tl.num_programs(0) so the fixed launch grid stays small.
    pid = tl.program_id(0)
    for idx in range(pid, O_BC, tl.num_programs(0)):
        ohw = idx % O_HWO
        bc = idx // O_HWO
        c = bc % C
        b = bc // C
        oh = ohw // O_W
        ow = ohw % O_W
        top = oh * st_h - pad_h
        left = ow * st_w - pad_w
        prod = 1.0
        for rr in tl.static_range(3):
            r = top + rr * dil_h
            for cc in tl.static_range(3):
                col = left + cc * dil_w
                v = tl.load(x_ptr + (b * C + c) * H * W + (r * H + col) * W,
                            mask=(r >= 0) & (r < H) & (col >= 0) & (col < W), other=1.0)
                prod = prod * v
        tl.store(out_ptr + bc * O_HWO + oh * O_W + ow, prod)


def _unfold_prod_triton(x, kernel_size, dilation, padding, stride):
    B, C, H, W = x.shape
    kh, kw = kernel_size
    dh, dw = dilation
    ph, pw = padding
    sh, sw = stride
    o_h = (H + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    o_w = (W + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    out = torch.empty((B, C, o_h, o_w), device=x.device, dtype=x.dtype)
    o_hwo = o_h * o_w
    o_bc = B * C
    _unfold_prod_kernel[(256,)](
        x, out, C, H, W, o_h, o_w, o_hwo, o_bc, dh, dw, ph, pw, sh, sw,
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
