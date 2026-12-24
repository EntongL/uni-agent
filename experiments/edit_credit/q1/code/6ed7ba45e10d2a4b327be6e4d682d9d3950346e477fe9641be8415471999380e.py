import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _conv3d_triu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    N, C_in, D_in, H_in, W_in,
    C_out, D_out, H_out, W_out,
    KD, KH, KW,
    SD, SH, SW,
    PD, PH, PW,
    DD, DH, DW,
    HAS_BIAS,
    TOTAL,
    BLOCK: tl.constexpr,
):
    num_progs = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for pid in range(pid0, TOTAL, num_progs):
        # Each iteration handles one (n, co, d, h)
        n = pid // (C_out * D_out * H_out)
        rem = pid % (C_out * D_out * H_out)
        co = rem // (D_out * H_out)
        rem2 = rem % (D_out * H_out)
        d = rem2 // H_out
        h = rem2 % H_out

        # triu: zero out where w < row, row = d * H_out + h
        row = d * H_out + h

        # Process output width in tiles of BLOCK
        for w0 in range(0, W_out, BLOCK):
            w_off = w0 + tl.arange(0, BLOCK)
            w_mask = w_off < W_out

            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for ci in range(C_in):
                for kd in range(KD):
                    for kh in range(KH):
                        for kw in range(KW):
                            # input coords
                            id_ = d * SD - PD + kd * DD
                            ih = h * SH - PH + kh * DH
                            if (id_ >= 0) & (id_ < D_in) & (ih >= 0) & (ih < H_in):
                                # weight: nn.Conv3d layout [C_out, C_in, KD, KH, KW]
                                wval = tl.load(w_ptr + (co * C_in + ci) * KD * KH * KW
                                               + kd * KH * KW + kh * KW + kw)
                                # input: x[n, ci, id_, ih, iw]
                                iw = w_off * SW - PW + kw * DW
                                in_mask = w_mask & (iw >= 0) & (iw < W_in)
                                xval = tl.load(
                                    x_ptr + ((n * C_in + ci) * D_in + id_) * H_in * W_in
                                    + ih * W_in + iw,
                                    mask=in_mask, other=0.0,
                                )
                                acc += xval * wval
            if HAS_BIAS:
                acc += tl.load(b_ptr + co)
            # triu mask: zero where w < row
            triu_mask = w_off >= row
            final_mask = w_mask & triu_mask
            out_off = ((n * C_out + co) * D_out + d) * H_out * W_out + h * W_out + w_off
            tl.store(out_ptr + out_off, tl.where(final_mask, acc, 0.0), mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=True):
        super().__init__()
        self.conv3d = nn.Conv3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation, bias=bias
        )

    def forward(self, x):
        N, C_in, D_in, H_in, W_in = x.shape
        C_out = self.conv3d.out_channels
        KD, KH, KW = self.conv3d.kernel_size
        SD, SH, SW = self.conv3d.stride
        PD, PH, PW = self.conv3d.padding
        DD, DH, DW = self.conv3d.dilation
        D_out = (D_in + 2 * PD - DD * (KD - 1) - 1) // SD + 1
        H_out = (H_in + 2 * PH - DH * (KH - 1) - 1) // SH + 1
        W_out = (W_in + 2 * PW - DW * (KW - 1) - 1) // SW + 1
        out = torch.empty((N, C_out, D_out, H_out, W_out), device=x.device, dtype=torch.float32)
        total = N * C_out * D_out * H_out
        grid = (256,)
        _conv3d_triu_kernel[grid](
            x, self.conv3d.weight, self.conv3d.bias, out,
            N, C_in, D_in, H_in, W_in,
            C_out, D_out, H_out, W_out,
            KD, KH, KW,
            SD, SH, SW,
            PD, PH, PW,
            DD, DH, DW,
            True,
            total,
            BLOCK=128,
        )
        return out
