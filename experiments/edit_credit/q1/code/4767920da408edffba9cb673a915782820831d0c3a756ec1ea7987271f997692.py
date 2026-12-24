import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    X, T1, T2, OUT,
    divisor,
    N, C1, C2,
    HW,
    BLOCK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_hw = tl.program_id(1)
    hw_offs = pid_hw * BLOCK + tl.arange(0, BLOCK)
    hw_mask = hw_offs < HW

    c_offs = tl.arange(0, C1)
    out_stride_n = (N + C1 + C2) * HW

    # ---- region 1: out[n, c, h, w] = x[n, c, h, w] / divisor  for c in [0, N)
    x_ptrs = X + pid_n * (N * HW) + c_offs[:, None] * HW + hw_offs[None, :]
    x = tl.load(x_ptrs, mask=hw_mask[None, :], other=0.0)
    out1_ptrs = OUT + pid_n * out_stride_n + c_offs[:, None] * HW + hw_offs[None, :]
    tl.store(out1_ptrs, x / divisor, mask=hw_mask[None, :])

    # ---- region 2: out[n, N + c, h, w] = tensor1[c]  for c in [0, C1)
    t1 = tl.load(T1 + c_offs)
    out2_ptrs = OUT + pid_n * out_stride_n + (N + c_offs)[:, None] * HW + hw_offs[None, :]
    tl.store(out2_ptrs, t1[:, None], mask=hw_mask[None, :])

    # ---- region 3: out[n, N + C1 + c, h, w] = tensor2[c]  for c in [0, C2)
    t2 = tl.load(T2 + c_offs)
    out3_ptrs = OUT + pid_n * out_stride_n + (N + C1 + c_offs)[:, None] * HW + hw_offs[None, :]
    tl.store(out3_ptrs, t2[:, None], mask=hw_mask[None, :])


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
            HW,
            BLOCK=BLOCK,
        )
        return out
