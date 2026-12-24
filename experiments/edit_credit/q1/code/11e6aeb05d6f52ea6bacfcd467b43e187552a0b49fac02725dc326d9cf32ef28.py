import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        shift,
                        C, H, W, OW,
                        K: tl.constexpr,
                        KH: tl.constexpr,
                        KW: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)

    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    # F.unfold layout: feature index f2 = i*K + j
    f2 = (kh[:, None] * K + kw[None, :])  # [KH, KW]
    kflat = f2.reshape(KH * KW)  # [KH*KW]

    for w in range(pid, C * H * W * OW, num):
        pid_c = w % C
        w1 = w // C
        pid_b = w1 % H
        w2 = w1 // H
        pid_oh = w2 % W
        pid_ow = w2 // W

        sh = (pid_oh + kh + shift) % H
        sw = (pid_ow + kw + shift) % W

        x = tl.load(X + pid_b * (C * H * W) + pid_c * (H * W) + sh[:, None] * W + sw[None, :])
        x = x.reshape(KH * KW)

        f = pid_c * (K * K) + kflat
        base = pid_b * (C * K * K * H * W) + pid_oh * W + pid_ow
        out_off = base + f * (H * W)
        tl.store(Out + out_off, x)


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kernel_size = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        B, C, H, W = x.shape
        K = self.kernel_size[0]
        KH, KW = K, K
        shift = self.shift_amount
        OH, OW = H - K + 1, W - K + 1
        out = torch.empty((B, C * K * K, OH, OW), device=x.device, dtype=x.dtype)

        grid = (256,)
        _roll_unfold_kernel[grid](x, out, shift, C, H, W, OW, K, KH=KH, KW=KW)
        return out.flatten(1, 3)
