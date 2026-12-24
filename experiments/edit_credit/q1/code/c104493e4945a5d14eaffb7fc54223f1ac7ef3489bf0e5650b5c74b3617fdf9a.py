import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interp_not_kernel(
    in_ptr, out_ptr,
    row0_ptr, row1_ptr, col0_ptr, col1_ptr,
    out_row_ptr, out_col_ptr,
    H_out_in, W_out_in,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h0v = tl.load(row0_ptr + pid_h * BLOCK_H + tl.arange(0, BLOCK_H))
    h1v = tl.load(row1_ptr + pid_h * BLOCK_H + tl.arange(0, BLOCK_H))
    w0v = tl.load(col0_ptr + pid_w * BLOCK_W + tl.arange(0, BLOCK_W))
    w1v = tl.load(col1_ptr + pid_w * BLOCK_W + tl.arange(0, BLOCK_W))
    orv = tl.load(out_row_ptr + pid_h * BLOCK_H + tl.arange(0, BLOCK_H))
    ocv = tl.load(out_col_ptr + pid_w * BLOCK_W + tl.arange(0, BLOCK_W))

    row = pid_c * H_out_in
    col0 = w0v
    col1 = w1v
    b00 = row + h0v + col0
    b01 = row + h0v + col1
    b10 = row + h1v + col0
    b11 = row + h1v + col1

    x00 = tl.load(in_ptr + b00)
    x01 = tl.load(in_ptr + b01)
    x10 = tl.load(in_ptr + b10)
    x11 = tl.load(in_ptr + b11)

    acc = x00
    acc = acc + x01
    acc = acc + x10
    acc = acc + x11
    val = acc > 0.0

    obase = row + orv + ocv
    tl.store(out_ptr + obase, val)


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
        xoh = (oh + 0.5) * sf - 0.5
        xow = (ow + 0.5) * sf - 0.5
        xih = (xoh + 0.5) / sf - 0.5
        xiw = (xow + 0.5) / sf - 0.5

        H_out_in = OH * OW
        W_out_in = OW

        h0 = xih.floor().to(torch.int32).contiguous()
        h1 = (xih.floor() + 1).to(torch.int32).contiguous()
        w0 = xiw.floor().to(torch.int32).contiguous()
        w1 = (xiw.floor() + 1).to(torch.int32).contiguous()
        orow = (torch.arange(OH, device=dev) * W_out_in).to(torch.int32).contiguous()
        ocol = torch.arange(OW, device=dev).to(torch.int32).contiguous()

        BH = 8
        BW = 16
        grid = (N * C, triton.cdiv(OH, BH), triton.cdiv(OW, BW))
        _interp_not_kernel[grid](
            x32, out,
            h0, h1, w0, w1, orow, ocol,
            H_out_in, W_out_in,
            BLOCK_H=BH, BLOCK_W=BW,
        )
        return out
