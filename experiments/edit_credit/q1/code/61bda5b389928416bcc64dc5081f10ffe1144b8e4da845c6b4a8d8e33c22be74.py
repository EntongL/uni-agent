import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_pixel_shuffle_kernel(
    x_ptr,          # input  (N, Cin_total, H, W)
    y_ptr,          # output (N, C, Hr, Wr)
    N, C, H, W, r,
    Hr, Wr,
    Cin_total,      # C * r * r
    BLOCK_HO: tl.constexpr,
    BLOCK_WO: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_ho = tl.program_id(1)
    pid_wo = tl.program_id(2)

    n = pid_nc // C
    c = pid_nc % C

    ho0 = pid_ho * BLOCK_HO
    wo0 = pid_wo * BLOCK_WO

    ho = ho0 + tl.arange(0, BLOCK_HO)[:, None]   # (BH,1)
    wo = wo0 + tl.arange(0, BLOCK_WO)[None, :]   # (1,BW)

    i = ho % r          # (BH,1)
    j = wo % r          # (1,BW)
    h = ho // r         # (BH,1)
    w = wo // r         # (1,BW)

    # input linear offset for x[n, cin, h, w], cin = c*r*r + i*r + j
    row_off = (n * Cin_total * H * W
               + (c * r * r + i * r) * (H * W)
               + h * W)                       # (BH,1)
    col_off = j * (H * W) + w                 # (1,BW)

    x_off = row_off + col_off                 # (BH,BW) broadcast
    xv = tl.load(x_ptr + x_off)
    xv = tl.maximum(xv, 0.0)

    # output offset for y[n, c, ho, wo]
    y_row = (n * C * Hr * Wr + c * Hr * Wr + ho * Wr)   # (BH,1)
    y_off = y_row + wo                                   # (BH,BW)

    ho_mask = (ho < Hr) & (wo < Wr)
    tl.store(y_ptr + y_off, xv, mask=ho_mask)


class ModelNew(nn.Module):
    def __init__(self, upscale_factor):
        super().__init__()
        self.r = upscale_factor

    def forward(self, x):
        r = self.r
        N, Cin_total, H, W = x.shape
        r2 = r * r
        C = Cin_total // r2
        Hr = H * r
        Wr = W * r
        y = torch.empty((N, C, Hr, Wr), device=x.device, dtype=x.dtype)

        BLOCK_HO = 16
        BLOCK_WO = 16
        grid = (N * C, triton.cdiv(Hr, BLOCK_HO), triton.cdiv(Wr, BLOCK_WO))
        _relu_pixel_shuffle_kernel[grid](
            x, y, N, C, H, W, r, Hr, Wr, Cin_total,
            BLOCK_HO=BLOCK_HO, BLOCK_WO=BLOCK_WO,
        )
        return y
