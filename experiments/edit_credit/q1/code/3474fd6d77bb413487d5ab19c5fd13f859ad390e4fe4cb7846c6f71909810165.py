import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, fill_ptr, out_ptr,
                    B, C_in, C_total, H, W,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    total = B * C_total * H * W
    HW = H * W

    for base in range(pid * BLOCK, total, stride * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        # offs = b*C_total*HW + c*HW + hw
        hw = offs % HW
        rem = offs // HW
        c = rem % C_total
        b = rem // C_total

        is_x = c < C_in

        # Region 0: x[b, c, hw]
        x_off = b * C_in * HW + c * HW + hw
        x_val = tl.load(x_ptr + x_off, mask=mask & is_x, other=0.0)

        # Region 1/2: fill[b, c] (precomputed = tensor1 or tensor2 value)
        f_off = b * C_total + c
        f_val = tl.load(fill_ptr + f_off, mask=mask & (~is_x), other=0.0)

        val = tl.where(is_x, x_val, f_val)
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_mid = self.channels - C_in
        C_total = self.channels + C_mid

        # Precompute the broadcast fill values for the two appended regions.
        fill = torch.cat(
            (self.tensor1.expand(C_mid, 1, 1).reshape(C_mid),
             self.tensor2.expand(C_mid, 1, 1).reshape(C_mid))
        )  # shape (2*C_mid,)
        fill = fill.repeat(B).reshape(B, C_total).to(x.dtype)

        out = torch.empty((B, C_total, H, W), dtype=x.dtype, device=x.device)

        div = self.divisor
        if not isinstance(div, torch.Tensor):
            div = float(div)
        x = torch.div(x, div)

        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, fill, out,
            B, C_in, C_total, H, W,
            BLOCK=BLOCK,
        )
        return out
