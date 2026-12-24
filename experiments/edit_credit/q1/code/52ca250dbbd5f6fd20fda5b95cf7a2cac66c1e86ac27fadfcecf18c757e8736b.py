import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr, div_ptr,
                    B, C_in, C_mid, C_total, H, W,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    total = B * C_total * H * W
    HW = H * W
    divisor = tl.load(div_ptr)

    for base in range(pid * BLOCK, total, stride * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        # offs = b*C_total*HW + c*HW + hw
        hw = offs % HW
        rem = offs // HW
        c = rem % C_total
        b = rem // C_total

        is_x = c < C_in
        is_t1 = (c >= C_in) & (c < C_in + C_mid)
        is_t2 = c >= (C_in + C_mid)

        # Region 0: x[b, c, hw] / divisor
        x_off = b * C_in * HW + c * HW + hw
        x_val = tl.load(x_ptr + x_off, mask=mask & is_x, other=0.0)
        val_x = x_val / divisor

        # Region 1: tensor1[c - C_in, 0, 0]
        t1_off = c - C_in
        t1_val = tl.load(t1_ptr + t1_off, mask=mask & is_t1, other=0.0)

        # Region 2: tensor2[c - C_in - C_mid, 0, 0]
        t2_off = c - C_in - C_mid
        t2_val = tl.load(t2_ptr + t2_off, mask=mask & is_t2, other=0.0)

        val = tl.where(is_x, val_x, tl.where(is_t1, t1_val, t2_val))
        tl.store(out_ptr + offs, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor
        self._div = None

    def forward(self, x):
        B, C_in, H, W = x.shape
        C_mid = self.channels - C_in
        C_total = self.channels + C_mid
        out = torch.empty((B, C_total, H, W), dtype=x.dtype, device=x.device)

        div = self.divisor
        if isinstance(div, torch.Tensor):
            div_t = div.to(device=x.device, dtype=x.dtype)
        else:
            div_t = torch.tensor(float(div), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out, div_t,
            B, C_in, C_mid, C_total, H, W,
            BLOCK=BLOCK,
        )
        return out
