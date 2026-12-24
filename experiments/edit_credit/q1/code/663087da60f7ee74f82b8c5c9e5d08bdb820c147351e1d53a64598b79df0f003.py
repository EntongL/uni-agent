import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        shift,
                        H, W,
                        K: tl.constexpr,
                        KH: tl.constexpr,
                        KW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    # source spatial coords (rolled, toroidal)
    sh = (pid_oh + kh + shift) % H
    sw = (pid_ow + kw + shift) % W

    # gather X[b, c, sh, sw] -> [KH, KW]
    x = tl.load(X + pid_b * (H * W) + pid_c * (H * W) + sh[:, None] * W + sw[None, :])

    # F.unfold layout: feature index f = c*K*K + k*K + i*K + j
    # store into Out[b, f, oh, ow] = Out[b, c*K*K + f2, oh, ow] where f2 = i*K+j
    f2 = (kh[:, None] * K + kw[None, :])  # [KH, KW]
    f = pid_c * (K * K) + f2
    out_off = pid_b * (K * K * H * W) + f * (H * W) + pid_oh * W + pid_ow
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
        out = torch.empty((B, C * K * K, H - K + 1, W - K + 1), device=x.device, dtype=x.dtype)

        grid = (B, C, H - K + 1, W - K + 1)
        _roll_unfold_kernel[grid](x, out, shift, H, W, K, KH=KH, KW=KW)
        return out.flatten(1, 3)
