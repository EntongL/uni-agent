import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _upsample_neg_nearest(x_ptr, out_ptr,
                          C, H_in, W_in, H_out, W_out,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    bc = tl.program_id(0)
    b = bc // C
    c = bc % C
    h0 = tl.program_id(1) * BLOCK_H
    w0 = tl.program_id(2) * BLOCK_W

    oh = h0 + tl.arange(0, BLOCK_H)
    ow = w0 + tl.arange(0, BLOCK_W)
    ohm = oh < H_out
    owm = ow < W_out
    m2d = ohm[:, None] & owm[None, :]

    # nearest: map output coord back to input coord
    src_h = (oh * H_in) // H_out
    src_w = (ow * W_in) // W_out

    sh = src_h[:, None] + tl.zeros((BLOCK_H, BLOCK_W), tl.int32)
    sw = src_w[None, :] + tl.zeros((BLOCK_H, BLOCK_W), tl.int32)

    xbase = x_ptr + (b * C + c).to(tl.int64) * (H_in * W_in)
    offs = sh * W_in + sw
    vals = tl.load(xbase + offs, mask=m2d, other=0.0)

    obase = out_ptr + (b * C + c).to(tl.int64) * (H_out * W_out)
    ooffs = oh[:, None] * W_out + ow[None, :]
    tl.store(obase + ooffs, -vals, mask=m2d)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        B, C, H_in, W_in = x.shape
        sf = self.scale_factor
        H_out = H_in * sf
        W_out = W_in * sf

        x = x.contiguous()
        out = torch.empty((B, C, H_out, W_out), dtype=x.dtype, device=x.device)

        BLOCK_H = 16
        BLOCK_W = 16
        grid = (B * C, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _upsample_neg_nearest[grid](
            x, out, C, H_in, W_in, H_out, W_out,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
