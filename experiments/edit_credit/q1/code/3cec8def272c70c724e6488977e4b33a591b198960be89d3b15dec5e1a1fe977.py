import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(X, Out,
                        shift: tl.constexpr,
                        H, W,
                        OH, OW, L,
                        C,
                        K: tl.constexpr,
                        KH: tl.constexpr,
                        KW: tl.constexpr,
                        T: tl.constexpr):
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_g = tl.program_id(2)

    for t in tl.static_range(T):
        pid_oh = t * 4
        for i in tl.static_range(KH):
            for j in tl.static_range(KW):
                sh = (pid_oh + i + shift) % H
                sw = (j + shift) % W
                x = tl.load(X + pid_b * (C * H * W) + pid_c * (H * W) + sh * W + sw)
                f = pid_c * (K * K) + i * K + j
                out_off = (pid_b * (K * K) + f) * L + pid_oh * OW + j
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
        L = OH * OW
        out = torch.empty((B, C * K * K, L), device=x.device, dtype=x.dtype)

        T = (OH + 3) // 4  # tile 4 output rows per program
        grid = (B, C, T)
        _roll_unfold_kernel[grid](x, out, shift, H, W, OH, OW, L, C,
                                  K, KH=KH, KW=KW, T=T)
        return out
