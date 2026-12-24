import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _inst_norm_kernel(
    X, Y, RM, RV, W, B,
    height, width,
    eps, momentum,
    NFEATURES,
    USE_INPUT_STATS: tl.constexpr,
    TILE: tl.constexpr,
):
    # Each program handles one (batch, channel) instance.
    # idx = b * num_features + c
    idx = tl.program_id(0)
    b = idx // NFEATURES
    c = idx % NFEATURES
    total_hw = height * width

    # Load the whole instance (height*width elements) as a flat 1D vector
    # TILE must be >= total_hw
    offs = tl.arange(0, TILE)
    mask = offs < total_hw
    ptr = X + idx * total_hw + offs
    v = tl.load(ptr, mask=mask, other=0.0)

    if USE_INPUT_STATS:
        mean = tl.sum(v) / total_hw
        v_centered = tl.where(mask, v - mean, 0.0)
        var = tl.sum(v_centered * v_centered) / total_hw
        rstd = 1.0 / tl.sqrt(var + eps)
        normed = v_centered * rstd
    else:
        rm = tl.load(RM + c)
        rv = tl.load(RV + c)
        rstd = 1.0 / tl.sqrt(rv + eps)
        normed = (v - rm) * rstd

    w_val = tl.load(W + c)
    b_val = tl.load(B + c)
    result = normed * w_val + b_val
    tl.store(Y + idx * total_hw + offs, result, mask=mask)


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
        batch_size, num_features, height, width = x.shape
        total_hw = height * width
        # pick a power-of-2 tile >= total_hw
        tile = 1
        while tile < total_hw:
            tile *= 2
        y = torch.empty_like(x)
        grid = (batch_size * num_features,)
        _inst_norm_kernel[grid](
            x, y, self.running_mean, self.running_var,
            self.weight, self.bias,
            height, width,
            self.eps, self.momentum,
            num_features,
            USE_INPUT_STATS=self.training,
            TILE=tile,
        )
        return y
