import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(
    X, Y, W, B, RM, RV,
    C, H, Wd,
    eps, momentum, train,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)  # one program per (n, c) instance
    c = pid % C
    n = pid // C

    base = (n * C + c) * (H * Wd)
    offs = tl.arange(0, BLOCK)
    mask = offs < (H * Wd)

    x = tl.load(X + base + offs, mask=mask, other=0.0)

    mean = tl.sum(x, axis=0) / (H * Wd)
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / (H * Wd)

    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c)
    b = tl.load(B + c)

    y = xc * rstd * w + b
    y = tl.where(mask, y, 0.0)
    tl.store(Y + base + offs, y)

    if train:
        rm = tl.load(RM + c)
        rv = tl.load(RV + c)
        new_rm = rm + momentum * (mean - rm)
        new_rv = rv + momentum * (var - rv)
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
        N, C, H, Wd = x.shape
        out = torch.empty_like(x)
        spatial = H * Wd
        BLOCK = triton.next_power_of_2(spatial)
        grid = (N * C,)
        _instance_norm_kernel[grid](
            x, out, self.weight, self.bias,
            self.running_mean, self.running_var,
            C, H, Wd,
            self.eps, self.momentum, self.training,
            BLOCK=BLOCK,
        )
        return out
