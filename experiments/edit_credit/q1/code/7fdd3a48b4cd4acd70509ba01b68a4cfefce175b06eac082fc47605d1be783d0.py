import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_kernel(X, W, B, OUT,
                          Wd, HW, eps, inv_hw,
                          BLOCK: tl.constexpr):
    # One program per (batch, channel) instance.  mean/var over the H*W spatial
    # dimension are computed with a single scalar reduction (sum of x and sum of
    # x^2), then the scalar affine is applied to the whole instance vector.
    n = tl.program_id(0)
    c = tl.program_id(1)
    base = (n * Wd + c) * HW

    offs = tl.arange(0, BLOCK)
    x = tl.load(X + base + offs)

    s1 = tl.sum(x, axis=0)
    s2 = tl.sum(x * x, axis=0)
    mean = s1 * inv_hw
    var = s2 * inv_hw - mean * mean
    rstd = 1.0 / tl.sqrt(var + eps)

    w = tl.load(W + c)
    b = tl.load(B + c)

    y = (x - mean) * rstd * w + b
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

        _instance_norm_kernel[(N, C)](
            x, self.weight, self.bias, out,
            Wd, HW, self.eps, 1.0 / HW,
            BLOCK=HW,
        )

        return out
