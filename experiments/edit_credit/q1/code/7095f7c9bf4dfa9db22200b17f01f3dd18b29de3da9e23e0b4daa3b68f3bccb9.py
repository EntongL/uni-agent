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
    start,
    count,
    KS_H: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)

    cs = tl.arange(0, BLOCK_C)
    cs = tl.where(cs < C, cs, 0)

    for w in range(start + pid * BLOCK_W, start + count, BLOCK_W):
        c = w % W
        r = (w // W) % H
        b = w // (W * H)

        # rolled source coords (torch.roll shifts (H,W) by +shift, wraps)
        ih = (r + shift) % H
        iw = (c + shift) % W

        vals = tl.load(x_ptr + ((b * H + ih) * W + iw) * C + cs)

        # out[b, c*ks_w + rh, c*W + r] = x[b, :, (r+shift)%H, (c+shift)%W]
        base = b * K * C * W + c * ks_w * C * W + r * C
        for rh in tl.static_range(KS_H):
            tl.store(out_ptr + base + rh * C * W + cs * W, vals)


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

        out = torch.empty((B, K * C, H * W), dtype=x.dtype, device=x.device)

        BLOCK_C = triton.next_power_of_2(C)
        N = B * H * W

        BLOCK_W = 64
        NPROG = 256
        step = NPROG * BLOCK_W
        for start in range(0, N, step):
            count = min(step, N - start)
            _roll_unfold_kernel[(NPROG,)](
                x, out,
                C, K, H, W,
                shift,
                ks_w,
                start,
                count,
                KS_H=ks_h,
                BLOCK_C=BLOCK_C,
                BLOCK_W=BLOCK_W,
            )
        return out
