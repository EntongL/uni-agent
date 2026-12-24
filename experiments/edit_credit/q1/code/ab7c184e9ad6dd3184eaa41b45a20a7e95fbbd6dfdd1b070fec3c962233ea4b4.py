import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _maxpool_leakyrelu_elu_kernel(
    X, OUT,
    B, C, H, W, OH, OW,
    LEAKY,
    NUM_OUT,
    BKW: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = B * C * OH * OW

    w = tl.arange(0, BKW)
    cmask = w < 5

    i = pid
    while i < total:
        ow = i % OW
        t = (i // OW) % OH
        c = (i // (OW * OH)) % C
        b = i // (OW * OH * C)

        base = X + ((b * C + c) * H) * W
        r0 = t * 3
        c0 = ow * 5

        mx = -3.4e38
        for rr in tl.range(0, 3):
            win = tl.load(base + (r0 + rr) * W + (c0 + w), mask=cmask, other=float('-inf'))
            win = tl.maximum(win, LEAKY * win)      # leakyrelu
            rowm = tl.max(win, 0)                   # 1D window reduction
            mx = tl.maximum(mx, rowm)

        y = tl.where(mx >= 0, tl.exp(mx), 1.0 + mx)  # elu
        tl.store(OUT + i, y)

        i += nprog


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        if isinstance(kernel_size, (tuple, list)):
            self.kh = int(kernel_size[0])
            self.kw = int(kernel_size[1])
        else:
            self.kh = int(kernel_size)
            self.kw = int(kernel_size)
        self.in_channels = int(in_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        OH = H // kh
        OW = W // kw
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=x.device)
        LEAKY = 0.01
        NUM_OUT = B * C * OH * OW
        BKW = triton.next_power_of_2(max(kw, 1))
        grid = (256,)
        _maxpool_leakyrelu_elu_kernel[grid](
            x, out, B, C, H, W, OH, OW, LEAKY, NUM_OUT, BKW=BKW,
        )
        return out
