import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_bn3d_eval_kernel(
    xs_ptr, y_ptr, w_ptr, b_ptr, rm_ptr, rv_ptr,
    s, eps,
    B, C, H, W, D,
    TILE: tl.constexpr,
):
    # eval-mode BatchNorm3d == per-feature affine transform applied elementwise:
    #   y = (x - running_mean) * rsqrt(running_var + eps) * weight + bias
    # xs already holds the rolled input (roll is a permutation of memory).
    NPROG = tl.num_programs(0)
    pid0 = tl.program_id(0)
    HWD = H * W * D
    CD = C * HWD
    WDTOT = W * D

    for it in range(0, B, NPROG):
        base = it * CD
        # ---- tile A: c = 0 .. C-1, contiguous in memory ----
        co = tl.arange(0, TILE)
        maskA = co < C
        x = tl.load(xs_ptr + base + co * HWD, mask=maskA)
        wt = tl.load(w_ptr + co, mask=maskA)
        bb = tl.load(b_ptr + co, mask=maskA)
        rm = tl.load(rm_ptr + co, mask=maskA)
        rv = tl.load(rv_ptr + co, mask=maskA)
        rstd = tl.rsqrt(rv + eps)
        tl.store(y_ptr + base + co * HWD, (x - rm) * rstd * wt + bb, mask=maskA)

        # ---- tile B: c = C .. 2C-1, contiguous in memory ----
        coB = co + C
        maskB = coB < (2 * C)
        x = tl.load(xs_ptr + base + coB * HWD, mask=maskB)
        wt = tl.load(w_ptr + coB, mask=maskB)
        bb = tl.load(b_ptr + coB, mask=maskB)
        rm = tl.load(rm_ptr + coB, mask=maskB)
        rv = tl.load(rv_ptr + coB, mask=maskB)
        rstd = tl.rsqrt(rv + eps)
        tl.store(y_ptr + base + coB * HWD, (x - rm) * rstd * wt + bb, mask=maskB)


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

        # roll over dims (0,1,2) is a permutation of memory; do it outside the
        # kernel so the Triton pass stays a plain contiguous elementwise transform.
        xs = torch.roll(x, shifts=(s, s, s), dims=(0, 1, 2)).contiguous()
        y = torch.empty_like(xs)

        TILE = min(64, triton.next_power_of_2(C))
        grid = (256,)
        _roll_bn3d_eval_kernel[grid](
            xs, y,
            self.batchnorm.weight, self.batchnorm.bias,
            self.batchnorm.running_mean, self.batchnorm.running_var,
            s, eps, B, C, H, W, D,
            TILE=TILE,
        )
        return y
