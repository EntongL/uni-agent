import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, fill_ptr, out_ptr, div_ptr,
                    B, C_in, C_total, H, W,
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

        # Region 0: x[b, c, hw] / divisor
        x_off = b * C_in * HW + c * HW + hw
        x_val = tl.load(x_ptr + x_off, mask=mask & is_x, other=0.0)
        x_val = x_val / divisor

        # Region 1/2: fill[b, c] (precomputed appended-channel value)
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
        C_total = self.channels
        # Appended channel counts (0 when channels == C_in).
        C_mid1 = self.channels - C_in
        C_mid2 = C_total - (C_in + C_mid1)

        # Precompute the appended-channel values (empty when counts are 0).
        parts = []
        if C_mid1 > 0:
            parts.append(self.tensor1.expand(C_mid1, 1, 1).reshape(C_mid1))
        if C_mid2 > 0:
            parts.append(self.tensor2.expand(C_mid2, 1, 1).reshape(C_mid2))
        if parts:
            fill = torch.cat(parts).repeat(B).reshape(B, C_total).to(x.dtype)
        else:
            fill = torch.empty((B, C_total), dtype=x.dtype, device=x.device)

        out = torch.empty((B, C_total, H, W), dtype=x.dtype, device=x.device)

        div = self.divisor
        if isinstance(div, torch.Tensor):
            div_t = div.to(device=x.device, dtype=x.dtype)
        else:
            div_t = torch.tensor(float(div), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, fill, out, div_t,
            B, C_in, C_total, H, W,
            BLOCK=BLOCK,
        )
        return out
