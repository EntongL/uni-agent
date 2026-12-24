import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_unfold_kernel(
    x_ptr, out_ptr,
    C, K, H, W,
    shift,
    ks_h, ks_w,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.program_id(1)
    c = tl.program_id(2)

    cs = tl.arange(0, BLOCK_C)
    cs = tl.where(cs < C, cs, 0)

    rh = r % ks_h
    rc = r // ks_h

    ih = ((c - rc + shift) % W)
    iw = ((r - rh + shift) % H)

    vals = tl.load(x_ptr + ((b * H + iw) * W + ih) * C + cs)

    optr = out_ptr + ((b * K + r) * C + cs) * W + c
    tl.store(optr, vals)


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
        grid = (B, K, W)
        _roll_unfold_kernel[grid](
            x, out,
            C, K, H, W,
            shift,
            ks_h, ks_w,
            BLOCK_C=BLOCK_C,
        )
        return out
