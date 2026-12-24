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
    pid = tl.program_id(0)
    # linear index n*HWD + h*WD + w*D + k, loop over tiles
    n = pid % B
    rem = pid // B
    h = rem % H
    rem = rem // H
    w = rem % W
    rem = rem // W
    k = rem % D

    base = ((n * H + h) * W + w) * D + k
    offs = tl.arange(0, TILE)

    n_s = (n - s) % B
    h_s = (h - s) % H
    w_s = (w - s) % W
    k_s = (k - s) % D
    x_base = ((n_s * H + h_s) * W + w_s) * D + k_s

    for i in tl.range(0, C, TILE):
        co = offs + i
        mask = co < C
        x = tl.load(x_ptr + x_base + co * (H * W * D), mask=mask)
        wt = tl.load(w_ptr + co, mask=mask)
        bb = tl.load(b_ptr + co, mask=mask)
        rm = tl.load(rm_ptr + co, mask=mask)
        rv = tl.load(rv_ptr + co, mask=mask)
        rstd = tl.rsqrt(rv + eps)
        y = (x - rm) * rstd * wt + bb
        tl.store(y_ptr + base + co * (H * W * D), y, mask=mask)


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

        HWD = H * W * D
        TILE = min(64, triton.next_power_of_2(C))
        # one program per spatial location (n,h,w,k); loop over C
        grid = (B * H * W * D,)
        _roll_bn3d_eval_kernel[grid](
            x, y,
            self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            s, eps, B, C, H, W, D,
            TILE=TILE,
        )
        return y
