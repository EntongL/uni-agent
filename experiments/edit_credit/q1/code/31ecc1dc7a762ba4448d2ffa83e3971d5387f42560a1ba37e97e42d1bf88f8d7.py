import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zeropad2d_gt_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    pad_l, pad_r, pad_t, pad_b,
    threshold,
    OW, OH,           # padded width / height
    CW, CH,           # C*W, C*(H*W) helper strides not used; computed inline
    total_out,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total_out

    # decompose flat output index i -> (b, c, oh, ow)
    # layout: ((b*C + c)*OH + oh)*OW + ow
    ow = offs % OW
    t1 = offs // OW
    oh = t1 % OH
    bc = t1 // OH
    c = bc % C
    b = bc // C

    # interior test
    interior_h = (oh >= pad_t) & (oh < (H + pad_t))
    interior_w = (ow >= pad_l) & (ow < (W + pad_l))
    interior = interior_h & interior_w & mask

    sh = oh - pad_t
    sw = ow - pad_l
    # clamp sh, sw to valid range for safe load (masked anyway)
    sh_c = tl.where(interior, sh, 0)
    sw_c = tl.where(interior, sw, 0)
    b_c = tl.where(interior, b, 0)
    c_c = tl.where(interior, c, 0)

    src_flat = ((b_c * C + c_c) * H + sh_c) * W + sw_c

    val = tl.load(x_ptr + src_flat, mask=interior, other=0.0)
    res = val > threshold

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_size, threshold):
        super().__init__()
        # padding_size = (left, right, top, bottom) for nn.ZeroPad2d
        self.pad_l = int(padding_size[0])
        self.pad_r = int(padding_size[1])
        self.pad_t = int(padding_size[2])
        self.pad_b = int(padding_size[3])
        self.threshold = threshold

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        pad_l = self.pad_l
        pad_r = self.pad_r
        pad_t = self.pad_t
        pad_b = self.pad_b
        OH = H + pad_t + pad_b
        OW = W + pad_l + pad_r
        total_out = B * C * OH * OW

        out = torch.empty((B, C, OH, OW), device=x.device, dtype=torch.bool)

        BLOCK_SIZE = 128
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)

        _zeropad2d_gt_kernel[grid](
            x, out,
            B, C, H, W,
            pad_l, pad_r, pad_t, pad_b,
            self.threshold,
            OW, OH,
            C * W, C * (H * W),
            total_out,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
