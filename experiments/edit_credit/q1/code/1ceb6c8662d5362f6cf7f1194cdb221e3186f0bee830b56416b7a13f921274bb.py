import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    B, C_in, C1, C2, C_out,
    HW,
    divisor,
    BLOCK: tl.constexpr,
):
    total = B * C_out * HW
    inv_div = 1.0 / divisor

    start = tl.program_id(0) * BLOCK
    step = tl.num_programs(0) * BLOCK
    for base in range(start, total, step):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total

        hw = offs % HW
        bc = offs // HW
        c = bc % C_out

        # region 0: c in [0, C_in) -> x / divisor
        m0 = mask & (c < C_in)
        val0 = tl.load(x_ptr + offs, mask=m0)
        out0 = val0 * inv_div

        # region 1: c in [C_in, C_in+C1) -> tensor1 broadcast
        m1 = mask & (c >= C_in) & (c < C_in + C1)
        c1 = c - C_in
        val1 = tl.load(t1_ptr + c1, mask=m1)
        out1 = val1

        # region 2: c in [C_in+C1, C_out) -> tensor2 broadcast
        m2 = mask & (c >= C_in + C1)
        c2 = c - C_in - C1
        val2 = tl.load(t2_ptr + c2, mask=m2)
        out2 = val2

        out = tl.where(m0, out0, 0.0)
        out = tl.where(m1, out1, out)
        out = tl.where(m2, out2, out)

        tl.store(out_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, C_in, H, W = x.shape
        HW = H * W
        C1 = self.tensor1.shape[0]
        C2 = self.tensor2.shape[0]
        C_out = C_in + C1 + C2
        out = torch.empty((B, C_out, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 1024
        grid = (256,)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            B, C_in, C1, C2, C_out,
            HW,
            self.divisor,
            BLOCK=BLOCK,
        )
        return out
