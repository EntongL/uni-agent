import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_eval_kernel(
    x_ptr, y_ptr, w_ptr, b_ptr, rm_ptr, rv_ptr,
    s, eps,
    B, C, H, W, D,
    TILE: tl.constexpr,
):
    NPROG = tl.num_programs(0)
    pid0 = tl.program_id(0)
    HWD = H * W * D
    CD = C * HWD
    WDTOT = W * D

    for loc in tl.range(pid0, B * H * W * D, NPROG):
        n = loc // (H * W * D)
        r = loc - n * (H * W * D)
        h = r // (W * D)
        r = r - h * (W * D)
        w = r // D
        k = r - w * D

        base = (n * H + h) * WDTOT + w * D + k
        n_s = (n - s) % B
        h_s = (h - s) % H
        w_s = (w - s) % W
        k_s = (k - s) % D
        x_base = (n_s * H + h_s) * WDTOT + w_s * D + k_s

        co = tl.arange(0, TILE)
        mask = co < C
        x = tl.load(x_ptr + x_base + co * HWD, mask=mask)
        wt = tl.load(w_ptr + co, mask=mask)
        bb = tl.load(b_ptr + co, mask=mask)
        rm = tl.load(rm_ptr + co, mask=mask)
        rv = tl.load(rv_ptr + co, mask=mask)
        rstd = tl.rsqrt(rv + eps)
        y = (x - rm) * rstd * wt + bb
        tl.store(y_ptr + base + co * HWD, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W, D = x.shape
        s = self.roll_amount
        eps = float(self.batchnorm.eps)
        y = torch.empty_like(x)

        TILE = min(64, triton.next_power_of_2(C))
        grid = (256,)
        _roll_bn3d_eval_kernel[grid](
            x, y,
            self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            s, eps, B, C, H, W, D,
            TILE=TILE,
        )
        return y
