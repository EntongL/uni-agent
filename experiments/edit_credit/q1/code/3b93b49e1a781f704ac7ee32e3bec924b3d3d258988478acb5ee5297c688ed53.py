import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        shift: tl.constexpr,
                        H, W,
                        OH, OW, L,
                        K: tl.constexpr,
                        KH: tl.constexpr,
                        KW: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)

    kh = tl.arange(0, KH)
    kw = tl.arange(0, KW)

    # F.unfold layout: feature index f = c*K*K + i*K + j
    f2 = (kh[:, None] * K + kw[None, :])          # [KH, KW]
    f = pid_c * (K * K) + f2                       # [KH, KW]

    # source spatial coords (rolled, toroidal). shift is constexpr int so
    # integer arithmetic is exact (no float-division modulo corruption).
    sh = (pid_oh + kh + shift) % H                 # [KH]
    sw = (kw + shift) % W                          # [KW]

    # gather X[b, c, sh, sw] -> [KH, KW]
    x = tl.load(X + pid_b * (H * W) + pid_c * (H * W) + sh[:, None] * W + sw[None, :])

    # out[b, f, oh*OW + ow]  (row-major [B, C*K*K, L])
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
        shift = int(self.shift_amount)
        OH, OW = H - K + 1, W - K + 1
        # F.unfold pads the feature dim to a multiple of ceil(OW/64)*64
        p = (64 - OW % 64) % 64
        L = OH * (OW + p)
        out = torch.empty((B, C * K * K, L), device=x.device, dtype=x.dtype)

        grid = (B, C, OH)
        _roll_unfold_kernel[grid](x, out, shift, H, W, OH, OW, L,
                                  K, KH=KH, KW=KW)
        return out
