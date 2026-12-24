import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(X, Out,
                                  B, C, H, W, OH, OW,
                                  KH, KW,
                                  T: tl.constexpr):
    # 1-D grid (b*c*oh). Each program owns a contiguous slice of one output
    # row (b, c, oh): T columns. All pointer offsets are built from constexpr
    # arange (loop var i is a constexpr int) -> BiSheng HIR accepts them. The
    # window is reduced over T lanes only, so per-program local memory stays
    # under the HIR UB ceiling, and the single 1-D grid dim stays <= 65535.
    pid = tl.program_id(0)

    r = pid // OH
    b = r // C
    c = r % C
    oh = pid % OH

    w = tl.arange(0, T)                 # T-lane row slice (OW == T here)
    w_mask = w < OW
    ohh = oh * KH                       # input row of this output row

    base = (b * C + c) * H * W + (ohh * W).to(tl.int64)
    acc = tl.load(X + base + w, mask=w_mask, other=-3.4e38)   # init from a load
    for i in range(1, KH):              # constexpr int (KH constexpr)
        v = tl.load(X + base + (i * W).to(tl.int64) + w, mask=w_mask, other=-3.4e38)
        acc = tl.maximum(acc, v)

    lr = tl.where(acc > 0.0, acc, acc * 0.01)        # LeakyReLU(0.01)
    elu = tl.where(lr > 0.0, lr, 1.0 - tl.exp(-lr))  # ELU(1.0)
    tl.store(Out + (b * C + c) * OH * OW + oh * OW + w, elu, mask=w_mask)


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

        T = 128 if OW >= 128 else triton.next_power_of_2(OW)
        grid = (B * C * OH,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, OH, OW, KH, KW, T=T,
        )
        return out
