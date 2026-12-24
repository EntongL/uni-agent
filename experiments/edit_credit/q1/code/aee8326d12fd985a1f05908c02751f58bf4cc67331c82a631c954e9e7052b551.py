import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _maxpool_leaky_elu_kernel(
    x_ptr, out_ptr,
    H, W, Hout, Wout,
    KH: tl.constexpr, KW: tl.constexpr,
    BH: tl.constexpr, BW: tl.constexpr,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // Wout
    col = pid % Wout

    i0 = row * KH
    j0 = col * KW

    # Load the contiguous KH x KW patch into a register array via a flat masked load.
    p = tl.arange(0, BLK)
    pmask = p < (KH * KW)
    kk = p // KW
    ww = p % KW
    src = (i0 + kk) * W + (j0 + ww)
    patch = tl.load(x_ptr + src, mask=pmask, other=float('-inf'))

    # Max over the whole patch (flat reduce is equivalent to a nested max).
    m = tl.max(patch, 0)

    # LeakyReLU(0.01) then ELU(alpha=1).
    lr = tl.where(m > 0.0, m, 0.01 * m)
    elu = tl.where(lr > 0.0, lr, tl.exp(lr) - 1.0)

    tl.store(out_ptr + pid, elu)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        B, C, H, W = x.shape
        if isinstance(self.kernel_size, (tuple, list)):
            KH, KW = int(self.kernel_size[0]), int(self.kernel_size[1])
        else:
            KH = KW = int(self.kernel_size)

        Hout = (H - KH) // KH + 1
        Wout = (W - KW) // KW + 1

        if Hout < 1 or Wout < 1 or B < 1 or C < 1:
            y = F.max_pool2d(x, self.kernel_size)
            return F.elu(F.leaky_relu(y))

        out = torch.empty((B, C, Hout, Wout), dtype=x.dtype, device=x.device)
        BLK = max(triton.next_power_of_2(KH * KW), 1)
        for b in range(B):
            for c in range(C):
                _maxpool_leaky_elu_kernel[(Hout * Wout,)](
                    x[b, c], out[b, c],
                    H, W, Hout, Wout,
                    KH=KH, KW=KW, BH=KH, BW=KW, BLK=BLK,
                )
        return out
