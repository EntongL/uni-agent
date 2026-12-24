import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(X, Out,
                                  B, C, H, W, OH, OW,
                                  KH, KW,
                                  BH: tl.constexpr, BW: tl.constexpr):
    # One scalar program == one output element (b, c, oh, ow).
    pid_bc = tl.program_id(0)
    pid_hw = tl.program_id(1)
    b = pid_bc // C
    c = pid_bc % C

    # Scalar 2D tile of output elements (no tl.arange -> no reduction buffer).
    oh = tl.arange(0, BH) + (pid_hw // BW) * BH
    ow = tl.arange(0, BW) + (pid_hw % BW) * BW

    base = (b * C + c) * H * W
    out_base = (b * C + c) * OH * OW
    ohc = oh[:, None]
    owc = ow[None, :]

    # Max over the KH x KW window, then LeakyReLU + ELU, then store.
    acc = tl.zeros((BH, BW), tl.float32)
    for i in range(KH):
        for j in range(KW):
            val = tl.load(X + base + (ohc * W + owc + i * W + j),
                          mask=ohc < OH and owc < OW, other=float("-inf"))
            acc = tl.maximum(acc, val)
    lr = tl.where(acc > 0.0, acc, acc * 0.01)   # LeakyReLU(0.01)
    elu = tl.where(lr > 0.0, lr, 1.0 - tl.exp(-lr))  # ELU(1.0)
    tl.store(Out + out_base + (ohc * OW + owc), elu, mask=ohc < OH and owc < OW)


def _tile(h, w, cap):
    bh = h
    bw = w
    while bh * bw > cap:
        if bh > bw:
            bh = (bh + 1) // 2
        else:
            bw = (bw + 1) // 2
    return bh, bw


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.in_channels = in_channels

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        KH, KW = self.kh, self.kw
        OH = (H - KH) // KH + 1
        OW = (W - KW) // KW + 1
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)

        BH, BW = _tile(OH, OW, cap=1024)
        HW = (OH // BH) * BW + BW  # padded HW programs, 1D grid dim
        grid = (B * C, HW)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, OH, OW, KH, KW,
            BH=BH, BW=BW,
        )
        return out
