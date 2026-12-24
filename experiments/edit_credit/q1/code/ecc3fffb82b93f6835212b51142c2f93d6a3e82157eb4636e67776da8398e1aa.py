import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _interp_ln_kernel(
    x_ptr, o_ptr,
    B, C, H, W, H_OUT, W_OUT, SCALE,
    NT_H, NT_W,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_t = tl.program_id(1)
    oh_tile = pid_t // NT_W
    ow_tile = pid_t % NT_W
    pid_b = pid_bc // C
    pid_c = pid_bc % C

    oh = oh_tile * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = ow_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    base = (pid_b * C + pid_c) * H * W

    # bilinear, align_corners=False:
    # input_coord = (out_coord + 0.5) * SCALE - 0.5, SCALE = in_size/out_size = 1/SF
    i = (oh + 0.5) * SCALE - 0.5
    j = (ow + 0.5) * SCALE - 0.5
    i0 = tl.floor(i).to(tl.int32)
    j0 = tl.floor(j).to(tl.int32)
    fi = i - i0.to(tl.float32)
    fj = j - j0.to(tl.float32)
    i1 = i0 + 1
    j1 = j0 + 1

    ohm = oh < H_OUT
    owm = ow < W_OUT
    i0c = tl.minimum(i0, H - 1)
    j0c = tl.minimum(j0, W - 1)
    i1c = tl.minimum(i1, H - 1)
    j1c = tl.minimum(j1, W - 1)

    p00 = base + i0c[:, None] * W + j0c[None, :]
    p10 = base + i1c[:, None] * W + j0c[None, :]
    p01 = base + i0c[:, None] * W + j1c[None, :]
    p11 = base + i1c[:, None] * W + j1c[None, :]
    m2d = ohm[:, None] & owm[None, :]

    a = tl.load(x_ptr + p00, mask=m2d, other=0.0)
    b = tl.load(x_ptr + p10, mask=m2d, other=0.0)
    c = tl.load(x_ptr + p01, mask=m2d, other=0.0)
    d = tl.load(x_ptr + p11, mask=m2d, other=0.0)

    val = a * ((1.0 - fi) * (1.0 - fj))[:, None] \
        + b * (fi * (1.0 - fj))[:, None] \
        + c * ((1.0 - fi) * fj)[None, :] \
        + d * (fi * fj)[None, :]

    # logical_not(float) -> bool: True iff val != 0.0
    ln = (val != 0.0)
    optr = o_ptr + (base + oh[:, None] * W_OUT + ow[None, :])
    tl.store(optr, ln, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        B, C, H, W = x.shape
        H_OUT = int(H * self.scale_factor)
        W_OUT = int(W * self.scale_factor)
        x32 = x.contiguous()

        if self.scale_factor == 2.0 and self.mode == "bilinear" and not self.align_corners:
            SCALE = float(H) / float(H_OUT)  # = 1/SF for this case
            BLOCK_H = 8
            BLOCK_W = 8
            NT_H = triton.cdiv(H_OUT, BLOCK_H)
            NT_W = triton.cdiv(W_OUT, BLOCK_W)
            grid = (B * C, NT_H * NT_W, 1)
            out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=torch.bool)
            _interp_ln_kernel[grid](
                x32, out, B, C, H, W, H_OUT, W_OUT, SCALE, NT_H, NT_W,
                BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
            )
            return out

        y = F.interpolate(x32, scale_factor=self.scale_factor, mode=self.mode,
                          align_corners=self.align_corners)
        return torch.logical_not(y)
