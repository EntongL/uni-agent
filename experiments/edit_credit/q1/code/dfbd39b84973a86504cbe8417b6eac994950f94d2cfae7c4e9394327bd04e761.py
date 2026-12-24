import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_eval_kernel(X, RM, RV, W, B, OUT,
                               Wd, HW,
                               eps,
                               BLOCK_SIZE: tl.constexpr):
    # Eval-mode instance norm: normalize with per-channel running stats.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * Wd + c) * HW

    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + base + offs)

    rm = tl.load(RM + c)
    rv = tl.load(RV + c)
    w = tl.load(W + c)
    b = tl.load(B + c)

    y = (x - rm) / tl.sqrt(rv + eps) * w + b
    tl.store(OUT + base + offs, y)


@triton.jit
def _instance_norm_train_kernel(X, W, B, OUT,
                                Wd, HW,
                                eps,
                                BLOCK_SIZE: tl.constexpr):
    # Training-mode instance norm: normalize with per (n,c) batch stats.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * Wd + c) * HW

    offs = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + base + offs)

    mean = tl.sum(x, axis=0) / HW
    xc = x - mean
    var = tl.sum(xc * xc, axis=0) / HW
    inv = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c)
    b = tl.load(B + c)

    y = xc * inv * w + b
    tl.store(OUT + base + offs, y)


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
        HW = H * Wd
        x = x.contiguous()
        out = torch.empty_like(x)

        block = 1
        while block < HW:
            block *= 2

        if self.training:
            _instance_norm_train_kernel[(N, C)](
                x, self.weight, self.bias, out,
                Wd, HW, self.eps, BLOCK_SIZE=block,
            )
            bm = x.view(N, C, -1).mean(dim=2)
            bv = x.view(N, C, -1).var(dim=2, unbiased=False)
            self.running_mean.data = (1.0 - self.momentum) * self.running_mean.data + self.momentum * bm
            self.running_var.data = (1.0 - self.momentum) * self.running_var.data + self.momentum * bv
        else:
            _instance_norm_eval_kernel[(N, C)](
                x, self.running_mean, self.running_var, self.weight, self.bias, out,
                Wd, HW, self.eps, BLOCK_SIZE=block,
            )

        return out
