import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(
    x1, x2, out,
    w1, b1, w2, b2,
    rm1, rv1, rm2, rv2,
    H, W, N,
    F1, F2,
    eps,
    BLOCK: tl.constexpr,
):
    pid_f = tl.program_id(0)
    pid_n = tl.program_id(1)

    HW = H * W
    offs = tl.arange(0, BLOCK)

    if pid_f < F1:
        f = pid_f
        base = (pid_n * F1 + f) * HW
        xptr = x1 + base
        wptr = w1 + f
        bptr = b1 + f
        rmptr = rm1 + f
        rvptr = rv1 + f
        optr = out + (pid_n * (F1 + F2) + f) * HW
    else:
        f = pid_f - F1
        base = (pid_n * F2 + f) * HW
        xptr = x2 + base
        wptr = w2 + f
        bptr = b2 + f
        rmptr = rm2 + f
        rvptr = rv2 + f
        optr = out + (pid_n * (F1 + F2) + F1 + f) * HW

    mean = tl.load(rmptr)
    var = tl.load(rvptr)
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(wptr)
    b = tl.load(bptr)

    for start in range(0, HW, BLOCK):
        s = start + offs
        mask = s < HW
        val = tl.load(xptr + s, mask=mask, other=0.0).to(tl.float32)
        y = (val - mean) * rstd * w + b
        tl.store(optr + s, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        N, F1, H, W = x1.shape
        F2 = x2.shape[1]
        out = torch.empty((N, F1 + F2, H, W), dtype=x1.dtype, device=x1.device)

        eps = self.bn1.eps

        grid = (F1 + F2, N)
        BLOCK = 1024
        _bn_cat_kernel[grid](
            x1, x2, out,
            self.bn1.weight, self.bn1.bias,
            self.bn2.weight, self.bn2.bias,
            self.bn1.running_mean, self.bn1.running_var,
            self.bn2.running_mean, self.bn2.running_var,
            H, W, N, F1, F2, eps,
            BLOCK=BLOCK,
        )
        return out
