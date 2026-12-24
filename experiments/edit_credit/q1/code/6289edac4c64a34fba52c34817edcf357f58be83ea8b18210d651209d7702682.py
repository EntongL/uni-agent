import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_not_kernel(
    in_ptr, out_ptr,
    sh_ptr, sw_ptr, wt_ptr, wb_ptr, wl_ptr, wr_ptr,
    H_in, W_in, H_out_in, W_out_in,
    SCALE_F,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    oh = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    ohf = oh.to(tl.float32)
    owf = ow.to(tl.float32)

    h0r = tl.load(sh_ptr + oh)
    h1r = h0r + 1
    w0r = tl.load(sw_ptr + ow)
    w1r = w0r + 1

    wt = tl.load(wt_ptr + oh)
    wb = tl.load(wb_ptr + oh)
    wl = tl.load(wl_ptr + ow)
    wr = tl.load(wr_ptr + ow)

    w00 = tl.where(wt > 0.5, 255.0, 0.0)
    w10 = tl.where(wb > 0.5, 255.0, 0.0)
    w01 = tl.where((wt > 0.5) & (wr > 0.5), 255.0, 0.0)
    w11 = tl.where((wb > 0.5) & (wr > 0.5), 255.0, 0.0)

    w00 = tl.where(w00 > 0.0, (w00 * 255.0) / 256.0, w00)
    w10 = tl.where(w10 > 0.0, (w10 * 255.0) / 256.0, w10)
    w01 = tl.where(w01 > 0.0, (w01 * 255.0) / 256.0, w01)
    w11 = tl.where(w11 > 0.0, (w11 * 255.0) / 256.0, w11)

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

    s = x00 + x01 + x10 + x11
    num = s * 256.0
    num = num + x00 * w00
    num = num + x01 * w01
    num = num + x10 * w10
    num = num + x11 * w11

    val = num > 0.0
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

        if not x.is_contiguous():
            x = x.contiguous()
        out = torch.empty((N, C, OH, OW), device=x.device, dtype=torch.bool)

        dev = x.device
        ohf = torch.arange(OH, device=dev, dtype=torch.float32)
        owf = torch.arange(OW, device=dev, dtype=torch.float32)
        xoh = (ohf + 0.5) * sf - 0.5
        xow = (owf + 0.5) * sf - 0.5
        xih = (xoh + 0.5) / sf - 0.5
        xiw = (xow + 0.5) / sf - 0.5
        sh = xih.floor().to(torch.int32).contiguous()
        sw = xiw.floor().to(torch.int32).contiguous()
        wth = (1.0 - (xih - xih.floor())).to(torch.float32).contiguous()
        wbh = (xih - xih.floor()).to(torch.float32).contiguous()
        wlt = (1.0 - (xiw - xiw.floor())).to(torch.float32).contiguous()
        wrr = (xiw - xiw.floor()).to(torch.float32).contiguous()

        H_out_in = OH * OW
        W_out_in = OW
        BH = 8
        BW = 16
        grid = (N * C, triton.cdiv(OH, BH), triton.cdiv(OW, BW))
        _interp_not_kernel[grid](
            x, out,
            sh, sw, wth, wbh, wlt, wrr,
            H, W, H_out_in, W_out_in,
            sf,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
