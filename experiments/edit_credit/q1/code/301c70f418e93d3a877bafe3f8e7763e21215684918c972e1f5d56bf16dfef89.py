import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(X, Out,
                                  B, C, H, W, OH, OW,
                                  KH, KW,
                                  P: tl.constexpr):
    # One program == one output element (b, c, oh, ow), mapped via a flat id
    # so the grid stays two small 1-D dims (each < 65535). All work is scalar:
    # zero tl.arange lanes -> no per-tile reduction / local-buffer overflow.
    pid = tl.program_id(0)

    r = pid // P
    bc = r // OH
    rem = r % OH
    b = bc // C
    c = bc % C
    oh = rem
    ow = pid % P

    # Max over the KH x KW window (strided window pooling, no padding).
    base = (b * C + c) * H * W
    acc = float("-inf")
    for i in range(KH):
        for j in range(KW):
            val = tl.load(X + base + (oh * W + ow) + i * W + j)
            acc = tl.maximum(acc, val)

    lr = tl.where(acc > 0.0, acc, acc * 0.01)        # LeakyReLU(0.01)
    elu = tl.where(lr > 0.0, lr, 1.0 - tl.exp(-lr))  # ELU(1.0)
    tl.store(Out + (b * C + c) * OH * OW + oh * OW + ow, elu)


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

        # Pick P so that grid = (B*C*OH*OW // P, P) has both dims < 65535.
        total = B * C * OH * OW
        P = OW
        while total // P > 65535:
            P *= 2
        if P > 65535:
            P = 1
        _maxpool_leakyrelu_elu_kernel[(total // P, P)](
            x, out, B, C, H, W, OH, OW, KH, KW,
            P=P,
        )
        return out
