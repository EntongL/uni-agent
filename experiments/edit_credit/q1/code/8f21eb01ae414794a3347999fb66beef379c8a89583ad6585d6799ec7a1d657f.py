import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(x_ptr, t1_ptr, t2_ptr, out_ptr,
                    B, C_in, C_mid, C_total, H, W,
                    divisor,
                    BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    total = B * C_total * H * W
    HW = H * W

    for base in range(pid * BLOCK, total, stride * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        # offs = b*C_total*H*W + c*H*W + hw
        hw = offs % HW
        c = (offs // HW) % C_total
        b = offs // (C_total * HW)

        val = tl.zeros((BLOCK,), dtype=x_ptr.dtype.element_ty)

        # Region 0: 0 <= c < C_in  -> x[b, c, hw] / divisor
        m0 = c < C_in
        x_off = b * C_in * HW + c * HW + hw
        x_val = tl.load(x_ptr + x_off, mask=m0 & mask, other=0.0)
        val += tl.where(m0, x_val / divisor, 0.0)

        # Region 1: C_in <= c < C_in + C_mid  -> tensor1[c - C_in, 0, 0]
        m1 = (c >= C_in) & (c < C_in + C_mid)
        t1_val = tl.load(t1_ptr + (c - C_in), mask=m1 & mask, other=0.0)
        val += tl.where(m1, t1_val, 0.0)

        # Region 2: C_in + C_mid <= c < C_total  -> tensor2[c - C_in - C_mid, 0, 0]
        m2 = c >= C_in + C_mid
        t2_val = tl.load(t2_ptr + (c - C_in - C_mid), mask=m2 & mask, other=0.0)
        val += tl.where(m2, t2_val, 0.0)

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
        out = torch.empty((B, C_total, H, W), dtype=x.dtype, device=x.device)

        divisor = self.divisor
        if isinstance(divisor, torch.Tensor):
            divisor = float(divisor.item())

        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, C_in, C_mid, C_total, H, W,
            divisor,
            BLOCK=BLOCK,
        )
        return out
