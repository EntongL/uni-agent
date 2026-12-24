import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _instance_norm_1d_kernel(
    X, W, B, OUT,
    C, L,
    eps,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_l = tl.arange(0, BLOCK_L)
    mask = offs_l < L

    x_ptr = X + pid * L + offs_l
    x = tl.load(x_ptr, mask=mask, other=0.0)

    # normalize over the spatial dimension L for this channel
    mean = tl.sum(x, axis=0) / L
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / L
    rstd = 1.0 / tl.sqrt(var + eps)

    y = xc * rstd

    w = tl.load(W + pid)
    b = tl.load(B + pid)
    y = y * w + b

    tl.store(OUT + pid * L + offs_l, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps, momentum, affine):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        # x: (C, L)  -> normalize over L per channel, per-channel affine
        C, L = x.shape
        x2 = x.contiguous()
        out = torch.empty_like(x2)
        BLOCK_L = triton.next_power_of_2(L)
        _instance_norm_1d_kernel[(C,)](
            x2, self.weight, self.bias, out,
            C, L, self.eps,
            BLOCK_L=BLOCK_L,
        )
        return out
