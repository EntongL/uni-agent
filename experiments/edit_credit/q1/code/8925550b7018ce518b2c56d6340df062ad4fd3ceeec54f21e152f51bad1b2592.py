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
    # Fused torch.roll(x, (shift, shift), dims=(2,3)) then F.unfold(x, (kh, kw)).
    # out has shape [N, C*kh*kw, H*W]; column l = h0*W + w0 holds, in patch-major
    # (channel-outer) order:
    #   out[n, c*kh*kw + kh_i*kw + kw_i, l]
    #       = x[n, c, (h0 + kh_i - shift) % H, (w0 + kw_i - shift) % W]
    # (equivalently x[n, c, (h0+kh_i) % H, (w0+kw_i) % W] of the rolled tensor).
    # A fixed grid of NPROG programs loops over contiguous tiles of columns.
    pid = tl.program_id(0)
    L = H * W
    P = C * kh * kw
    base = pid * NTILE

    ci = tl.arange(0, BLOCK_C)
    pi = tl.arange(0, 32)
    mask_p = (pi < kh) * (pi >= 0)
    kh_i = pi // kw
    kw_i = pi % kw

    for it in range(NTILE):
        col = base + it
        n = col // L
        l = col % L
        h0 = l // W
        w0 = l % W

        src_h = (h0 + kh_i - shift) % H
        src_w = (w0 + kw_i - shift) % W

        # x[c, src_h, src_w] -> [BLOCK_C, 32]
        xbase = x_ptr + n * (C * H * W) + src_h * W + src_w
        xvals = tl.load(xbase + ci[:, None] * (H * W) + pi[None, :],
                        mask=(ci[:, None] < C) & mask_p[None, :], other=0.0)
        # transpose to [32, BLOCK_C] and flatten to patch-major [kh*kw, C]
        out = tl.reshape(xvals, (BLOCK_C, 32))
        out = tl.permute(out, (1, 0))
        out = tl.reshape(out, (32 * BLOCK_C,))

        offs = ci[:, None] * (kh * kw) + pi[None, :]
        mask_out = (ci[:, None] < C) & mask_p[None, :]
        tl.store(out_ptr + n * (L * P) + l * P + tl.reshape(offs, (32 * BLOCK_C,)),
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
        out = torch.empty((N, C * kh * kw, L), device=x.device, dtype=x.dtype)
        BLOCK_C = max(1, triton.next_power_of_2(C))
        NPROG = 256
        NTILE = (N * L + NPROG - 1) // NPROG
        _roll_unfold_kernel[(NPROG,)](
            x, out, N, C, H, W, kh, kw, shift, NPROG, NTILE,
            BLOCK_C=BLOCK_C,
        )
        return out
