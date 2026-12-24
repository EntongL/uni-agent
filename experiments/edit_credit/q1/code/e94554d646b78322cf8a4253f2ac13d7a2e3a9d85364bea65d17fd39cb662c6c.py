import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    kh, kw, shift,
    NPROG, NTILE,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    L = H * W
    Lp = N * H * W
    P = C * kh * kw
    base = pid * NTILE
    ci = tl.arange(0, BLOCK_C)
    pi = tl.arange(0, 32)
    mask_p = (pi < kh) * (pi >= 0)
    kh_i = pi // kw
    kw_i = pi % kw

    for it in range(NTILE):
        col = base + it
        n = col // (H * W)
        h = (col % (H * W)) // W
        w = col % W

        h2 = (h + kh_i) % H
        w2 = (w + kw_i) % W
        src_h = (h2 - shift) % H
        src_w = (w2 - shift) % W

        # x[c, src_h, src_w] -> [BLOCK_C, 32]
        xbase = x_ptr + n * (C * H * W) + src_h * W + src_w
        xvals = tl.load(xbase + ci[:, None] * (H * W) + pi[None, :],
                        mask=(ci[:, None] < C) & mask_p[None, :], other=0.0)
        out = tl.reshape(xvals, (BLOCK_C, 32))
        out = tl.permute(out, (1, 0))
        out = tl.reshape(out, (32 * BLOCK_C,))

        offs = ci[:, None] * (kh * kw) + pi[None, :]
        mask_out = (ci[:, None] < C) & mask_p[None, :]
        lp = (n * H + h) * W + w
        tl.store(out_ptr + n * (Lp * P) + lp * P + tl.reshape(offs, (32 * BLOCK_C,)),
                 out, mask=tl.reshape(mask_out, (32 * BLOCK_C,)))


class ModelNew(nn.Module):
    def __init__(self, shift_amount, batch_size, input_channels, kernel_size, height, width):
        super().__init__()
        self.shift_amount = shift_amount
        self.batch_size = batch_size
        self.input_channels = input_channels
        self.kh, self.kw = kernel_size
        self.height = height
        self.width = width

    def forward(self, x):
        N, C, H, W = x.shape
        kh, kw = self.kh, self.kw
        shift = self.shift_amount
        L = H * W
        Lp = N * H * W
        out = torch.empty((N, C * kh * kw, Lp), device=x.device, dtype=x.dtype)
        BLOCK_C = max(1, triton.next_power_of_2(C))
        NPROG = 256
        NTILE = (N * L + NPROG - 1) // NPROG
        _roll_unfold_kernel[(NPROG,)](
            x, out, N, C, H, W, kh, kw, shift, NPROG, NTILE,
            BLOCK_C=BLOCK_C,
        )
        return out
