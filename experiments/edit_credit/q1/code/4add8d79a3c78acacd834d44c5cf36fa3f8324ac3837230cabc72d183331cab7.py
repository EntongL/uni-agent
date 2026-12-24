import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    divisor,
    C, HW, OUT_HW,
    C1: tl.constexpr,
    C2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    hw_offs = pid_hw * BLOCK + tl.arange(0, BLOCK)
    hw_mask = hw_offs < HW

    base_out = OUT + pid_n * OUT_HW

    # region 1: out[n, c, h, w] = x[n, c, h, w] / divisor  for c in [0, C)
    c_offs = tl.arange(0, C)
    x_ptrs = X + pid_n * (C * HW) + c_offs[:, None] * HW + hw_offs[None, :]
    x = tl.load(x_ptrs, mask=hw_mask[None, :], other=0.0)
    out1 = base_out + c_offs[:, None] * HW + hw_offs[None, :]
    tl.store(out1, x / divisor, mask=hw_mask[None, :])

    # region 2: out[n, C + c, h, w] = tensor1[c]  for c in [0, C1)
    c1_offs = tl.arange(0, C1)
    t1 = tl.load(T1 + c1_offs)
    out2 = base_out + (C + c1_offs)[:, None] * HW + hw_offs[None, :]
    tl.store(out2, t1[:, None], mask=hw_mask[None, :])

    # region 3: out[n, C + C1 + c, h, w] = tensor2[c]  for c in [0, C2)
    c2_offs = tl.arange(0, C2)
    t2 = tl.load(T2 + c2_offs)
    out3 = base_out + (C + C1 + c2_offs)[:, None] * HW + hw_offs[None, :]
    tl.store(out3, t2[:, None], mask=hw_mask[None, :])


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
            C, HW, total * HW,
            C1=C1, C2=C2, BLOCK=BLOCK,
        )
        return out
