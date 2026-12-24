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
    pid_b = tl.program_id(0)
    pid_ow = tl.program_id(1)

    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)
    f2 = (kh[:, None] * K + kw[None, :])  # [KH, KW] feature offset i*K+j

    sw = (pid_ow + kw + shift) % W  # [KW]

    for c in range(0, C):
        for oh in range(0, H - K + 1):
            sh = (oh + kh + shift) % H  # [KH]
            x = tl.load(X + pid_b * (C * H * W) + c * (H * W) + sh[:, None] * W + sw[None, :])
            f = c * (K * K) + f2
            out_off = pid_b * (C * K * K * H * W) + f * (H * W) + oh * W + pid_ow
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

        grid = (B, OW)
        _roll_unfold_kernel[grid](x, out, shift, C, H, W, OW, K, KH=KH, KW=KW)
        return out.flatten(1, 3)
