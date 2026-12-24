import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_not_kernel(
    in_ptr, out_ptr,
    oh_ptr, ow_ptr,
    H_out_in, W_out_in,
    SCALE_F, INV_SF,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    ohf = tl.load(oh_ptr + oh)
    owf = tl.load(ow_ptr + ow)

    # x_in(o) = ((o+1/2)*sf - 1/2 + 1/2)/sf - 1/2 = (o+1/2)/sf - 1/2 = 2*(o+1/2)-1/2
    xh_in = (ohf + 0.5) * INV_SF - 0.5
    xw_in = (owf + 0.5) * INV_SF - 0.5

    h0 = tl.floor(xh_in).to(tl.int32)
    w0 = tl.floor(xw_in).to(tl.int32)
    h1 = h0 + 1
    w1 = w0 + 1

    h0r = h0.to(tl.float32)
    h1r = h1.to(tl.float32)
    w0r = w0.to(tl.float32)
    w1r = w1.to(tl.float32)

    fh = xh_in - h0r
    fw = xw_in - w0r

    wt = 1.0 - fh
    wb = fh
    wl = 1.0 - fw
    wr = fw

    b00 = (pid_c * H_out_in + h0r[:, None]) * W_out_in + w0r[None, :]
    b01 = (pid_c * H_out_in + h0r[:, None]) * W_out_in + w1r[None, :]
    b10 = (pid_c * H_out_in + h1r[:, None]) * W_out_in + w0r[None, :]
    b11 = (pid_c * H_out_in + h1r[:, None]) * W_out_in + w1r[None, :]

    mask = (oh[:, None] < H_out_in) & (ow[None, :] < W_out_in)
    other = 0.0
    x00 = tl.load(in_ptr + b00, mask=mask, other=other)
    x01 = tl.load(in_ptr + b01, mask=mask, other=other)
    x10 = tl.load(in_ptr + b10, mask=mask, other=other)
    x11 = tl.load(in_ptr + b11, mask=mask, other=other)

    a00 = x00 * wt
    a01 = x01 * wt
    a10 = x10 * wb
    a11 = x11 * wb

    p00 = a00 * wl
    p01 = a01 * wl
    p10 = a10 * wr
    p11 = a11 * wr

    s00 = p00 + p01
    s10 = p10 + p11
    acc = s00 + s10

    val = acc > 0.0
    tl.store(out_ptr + b00, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode, align_corners):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        N, C, H, W = x.shape
        sf = float(self.scale_factor)
        OH = int(round(H * sf))
        OW = int(round(W * sf))

        x32 = x.float()
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.bool)

        dev = x.device
        oh = torch.arange(OH, device=dev, dtype=torch.float32)
        ow = torch.arange(OW, device=dev, dtype=torch.float32)

        H_out_in = OH * OW
        W_out_in = OW
        BH = 8
        BW = 16
        grid = (N * C, triton.cdiv(OH, BH), triton.cdiv(OW, BW))
        _interp_not_kernel[grid](
            x32, out,
            oh, ow,
            H_out_in, W_out_in,
            sf, 1.0 / sf,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
