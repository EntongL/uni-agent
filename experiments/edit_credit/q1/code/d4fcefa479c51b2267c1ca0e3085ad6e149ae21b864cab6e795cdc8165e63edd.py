import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    X, W, B, RM, RV, OUT,
    H, Wd, HW,
    eps, momentum,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    c = pid % Wd
    n = pid // Wd

    base = X + (n * Wd + c) * HW
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < HW
    x = tl.load(base + offs, mask=mask, other=0.0)

    mean = tl.sum(x) / HW
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc) / HW
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c)
    b = tl.load(B + c)
    y = (x - mean) * rstd * w + b
    tl.store(OUT + (n * Wd + c) * HW + offs, y, mask=mask)

    # update running stats (biased, like torch batch_update_running_stats)
    rm = tl.load(RM + c)
    rv = tl.load(RV + c)
    new_rm = (1.0 - momentum) * rm + momentum * mean
    new_rv = (1.0 - momentum) * rv + momentum * var
    tl.store(RM + c, new_rm)
    tl.store(RV + c, new_rv)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.running_mean = nn.Parameter(torch.zeros(num_features), requires_grad=False)
        self.running_var = nn.Parameter(torch.ones(num_features), requires_grad=False)
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        x2 = x.contiguous()
        out = torch.empty_like(x2)

        BLOCK_SIZE = triton.next_power_of_2(HW)
        grid = (N * C,)
        _instance_norm_kernel[grid](
            x2, self.weight, self.bias, self.running_mean, self.running_var, out,
            H, W, HW,
            self.eps, self.momentum,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
