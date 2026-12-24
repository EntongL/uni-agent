import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1_ptr, x2_ptr, out_ptr,
    rstd1_ptr, rstd2_ptr,
    HW, N1, N2,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    total = N1 + N2
    n = pid // HW
    hw = pid % HW
    if n < N1:
        x_ptr = x1_ptr
        rstd_ptr = rstd1_ptr
        src_base = pid * N1 * HW + n * HW
    else:
        x_ptr = x2_ptr
        rstd_ptr = rstd2_ptr
        src_base = pid * N2 * HW + (n - N1) * HW
    offs = tl.arange(0, BLK)
    mask = offs < HW
    x = tl.load(x_ptr + src_base + hw + offs, mask=mask, other=0.0)
    rstd = tl.load(rstd_ptr + n)
    y = x * rstd
    out_base = pid * total * HW + n * HW
    tl.store(out_ptr + out_base + hw + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2
        self.hw = 32 * 32
        self.blk = 128

    def forward(self, x1, x2):
        batch = x1.shape[0]
        n1 = self.num_features1
        n2 = self.num_features2
        total = n1 + n2
        out = torch.empty((batch, total, x1.shape[2], x1.shape[3]),
                          device=x1.device, dtype=x1.dtype)
        mean1 = x1.mean(dim=(0, 2, 3))
        var1 = x1.var(dim=(0, 2, 3), unbiased=False)
        rstd1 = torch.rsqrt(var1 + 1e-5)
        mean2 = x2.mean(dim=(0, 2, 3))
        var2 = x2.var(dim=(0, 2, 3), unbiased=False)
        rstd2 = torch.rsqrt(var2 + 1e-5)
        grid = (batch * total,)
        _bn_cat_kernel[grid](
            x1, x2, out,
            rstd1, rstd2,
            self.hw, n1, n2,
            BLK=self.blk,
        )
        return out
