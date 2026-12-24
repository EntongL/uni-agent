import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    divisor,
    C, C1, C2,
    HW, OUT_HW,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    hw_offs = pid_hw * BLOCK + tl.arange(0, BLOCK)
    hw_mask = hw_offs < HW

    base_x = X + pid_n * (C * HW)
    base_out = OUT + pid_n * OUT_HW

    for c in tl.range(0, C + C1 + C2):
        out_row = base_out + c * HW + hw_offs
        val = tl.load(base_x + c * HW + hw_offs, mask=hw_mask, other=0.0) / divisor

        # Safe (in-bounds) scalar reads for the two concatenated parameter tensors.
        i1 = tl.minimum(c - C, C1 - 1)
        i2 = tl.minimum(c - C - C1, C2 - 1)
        t1v = tl.load(T1 + i1)
        t2v = tl.load(T2 + i2)

        val = tl.where(c < C, val, tl.where(c < (C + C1), t1v, t2v))
        tl.store(out_row, val, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor
        self.C1 = tensor2_shape[0]
        self.C2 = channels - 2 * tensor1_shape[0]

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        C1 = self.C1
        C2 = self.C2
        total = C + C1 + C2
        out = torch.empty((N, total, H, W), device=x.device, dtype=x.dtype)

        BLOCK = 256
        grid = (N, triton.cdiv(HW, BLOCK))
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            self.divisor,
            C, C1, C2,
            HW, total * HW,
            BLOCK=BLOCK,
        )
        return out
