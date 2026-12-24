import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(X, Out,
                   H, W, OH, OW, L, C,
                   K: tl.constexpr,
                   KH: tl.constexpr,
                   KW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)

    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    f2 = (kh[:, None] * K + kw[None, :])          # [KH, KW]
    f = pid_c * (K * K) + f2                       # [KH, KW]

    sh = pid_oh + kh                               # [KH]
    sw = kw                                        # [KW]

    x = tl.load(X + pid_b * (C * H * W) + pid_c * (H * W) + sh[:, None] * W + sw[None, :])

    out_off = (pid_b * (K * K) + f) * L + pid_oh * OW + kw[None, :]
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
        OH, OW = H - K + 1, W - K + 1
        L = OH * OW

        # toroidal roll via a framework op (matches reference's memory layout)
        xr = torch.roll(x, shifts=(self.shift_amount, self.shift_amount), dims=(2, 3))

        # im2col/unfold computed in a Triton kernel
        out = torch.empty((B, C * K * K, L), device=x.device, dtype=x.dtype)
        grid = (B, C, OH)
        _unfold_kernel[grid](xr, out, H, W, OH, OW, L, C, K, KH=KH, KW=KW)

        # flatten with a framework op (device-correct layout, like F.unfold's view)
        return out.reshape(B, C * K * K, OH, OW).flatten(1, 3)
