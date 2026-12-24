import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    C, K, H, W,
    shift,
    ks_w,
    N,              # H*W total output rows per batch
    NITER,          # ceil(N / BLOCK_N)
    KS_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Fixed grid of B programs (well below the 65535 coreDim cap); each program
    # loops over its batch's H*W rows in tiles of BLOCK_N.
    b = tl.program_id(0)

    cs = tl.arange(0, BLOCK_C)
    cs = tl.where(cs < C, cs, 0)
    n = tl.arange(0, BLOCK_N)

    x_base = b * H * W * C
    out_base = b * K * C * W

    for i in tl.range(0, NITER):
        r0 = i * BLOCK_N
        r = r0 + n  # [BLOCK_N]

        # rolled source coords (torch.roll shifts (H,W) by +shift, wraps)
        ih = (r % W + shift) % H   # [BLOCK_N]
        iw = (r // W + shift) % W  # [BLOCK_N]

        # explicit [BLOCK_N, BLOCK_C] index grids
        x_off = x_base + (ih * W + iw)[:, None] * C + cs[None, :]
        vals = tl.load(x_ptr + x_off)  # [BLOCK_N, BLOCK_C]

        # out[b, c*ks_w + rh, c*W + r] = x[b, :, (r+shift)%H, (c+shift)%W]
        c = r % W  # [BLOCK_N]
        row_off = c * ks_w * C * W + r * C  # [BLOCK_N]
        out_off = out_base + row_off[:, None] + cs[None, :]  # [BLOCK_N, BLOCK_C]
        for rh in tl.static_range(KS_H):
            tl.store(out_ptr + out_off + rh * C * W, vals)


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
        ks_h, ks_w = self.kernel_size
        shift = self.shift_amount
        K = ks_h * ks_w
        N = H * W

        out = torch.empty((B, K * C, N), dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_N = 64
        NITER = (N + BLOCK_N - 1) // BLOCK_N
        _roll_unfold_kernel[(B,)](
            x, out,
            C, K, H, W,
            shift,
            ks_w,
            N, NITER,
            KS_H=ks_h,
            BLOCK_C=BLOCK_C,
            BLOCK_N=BLOCK_N,
        )
        return out
