import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _zpad_ln_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                    B, C, H, W, OH, OW,
                    PTL, PTT, PBR, PBB,
                    eps,
                    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // (OH * OW)
    rem = pid % (OH * OW)
    h = rem // OW
    w = rem % OW

    # gather the C source rows (each a HW vector, zero-padded outside [H,W))
    base = b * C * H * W
    chs = tl.arange(0, C)
    idx = tl.arange(0, BLOCK_H * BLOCK_W)
    i = idx // BLOCK_W
    j = idx % BLOCK_W
    inH = i < H
    inW = j < W
    src = (b * C * H * W + chs[:, None, None] * (H * W)
           + i[None, :, None] * W + j[None, None, :])
    xv = tl.load(x_ptr + src, mask=(chs[:, None, None] < C) & inH[None, :, None] & inW[None, None, :], other=0.0)
    xv = tl.where(inH[None, :, None] & inW[None, None, :], xv, 0.0)

    # layernorm along the C axis (size C)
    mean = tl.sum(xv, 0) / C
    xc = xv - mean[None, :, :]
    var = tl.sum(xc * xc, 0) / C
    rstd = tl.rsqrt(var + eps)
    wv = tl.load(w_ptr + chs)
    bv = tl.load(b_ptr + chs)
    outv = xc * (rstd[None, :, :] * wv[:, None, None]) + bv[:, None, None]

    # scatter into the padded output grid
    oidx = (b * C * OH * OW + chs[:, None, None] * (OH * OW)
            + (h + PTL) * OW + (w + PTT))
    omask = (chs[:, None, None] < C) & ((h + PTL) < OH) & ((w + PTT) < OW)
    tl.store(out_ptr + oidx, outv, mask=omask)


def _launch(x, weight, bias, eps, C, H, W, pad, BLOCK_H, BLOCK_W):
    ptl, ptr, ptt, pbb = pad
    OH = H + ptt + pbb
    OW = W + ptl + ptr
    B = x.shape[0]
    out = torch.empty((B, C, OH, OW), device=x.device, dtype=x.dtype)
    grid = (B * OH * OW,)
    _zpad_ln_kernel[grid](x, weight, bias, out,
                          B, C, H, W, OH, OW,
                          ptl, ptt, ptr, pbb,
                          eps,
                          BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
    return out


class ModelNew(nn.Module):
    def __init__(self, num_channels, padding):
        super().__init__()
        self.C = int(num_channels)
        self.pad = tuple(int(p) for p in padding)
        self.register_buffer("weight", torch.ones(self.C, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(self.C, dtype=torch.float32))
        self.eps = 1e-5

    def forward(self, x):
        C = self.C
        H = x.shape[2]
        W = x.shape[3]
        BLOCK_H = triton.next_power_of_2(max(1, H))
        BLOCK_W = triton.next_power_of_2(max(1, W))
        return _launch(x, self.weight, self.bias, self.eps, C, H, W, self.pad, BLOCK_H, BLOCK_W)
