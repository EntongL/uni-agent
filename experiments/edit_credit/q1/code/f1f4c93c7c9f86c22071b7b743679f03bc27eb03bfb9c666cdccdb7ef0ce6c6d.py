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
    pid_c = tl.program_id(1)

    base_out = OUT + pid_n * OUT_HW + pid_c * HW
    out_offs = tl.arange(0, BLOCK)

    if pid_c < C:
        src_offs = pid_n * (C * HW) + pid_c * HW + out_offs
        x = tl.load(X + src_offs, mask=out_offs < HW, other=0.0)
        tl.store(base_out + out_offs, x / divisor, mask=out_offs < HW)
    elif pid_c < (C + C1):
        val = tl.load(T1 + (pid_c - C))
        tl.store(base_out + out_offs, val, mask=out_offs < HW)
    else:
        val = tl.load(T2 + (pid_c - C - C1))
        tl.store(base_out + out_offs, val, mask=out_offs < HW)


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

        BLOCK = 1024
        grid = (N, total)
        _div_cat_kernel[grid](
            x, self.tensor1, self.tensor2, out,
            self.divisor,
            C, C1, C2,
            HW, total * HW,
            BLOCK=BLOCK,
        )
        return out
