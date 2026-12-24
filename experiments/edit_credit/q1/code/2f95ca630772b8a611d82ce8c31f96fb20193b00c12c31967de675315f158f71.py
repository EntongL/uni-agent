import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_batchnorm_kernel(
    X, OUT,
    W, B,
    RM, RV,
    N, C,
    slope,
    eps,
    momentum,
    has_affine,
    BLOCK_SIZE: tl.constexpr,
):
    # x is (N, C) row-major: x[n, c] = X[n*C + c].
    # One program per channel c = pid; batch axis n has stride C.
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # ---- LeakyReLU over the batch (N) axis for channel pid ----
    x = tl.load(X + offs * C + pid, mask=mask, other=0.0)
    y = tl.where(x >= 0.0, x, slope * x)

    # ---- batch statistics over the batch (N) axis (train-mode BN) ----
    yf = y.to(tl.float32)
    s1 = tl.sum(yf, 0)
    s2 = tl.sum(yf * yf, 0)
    mean_c = s1 / N
    var_c = s2 / N - mean_c * mean_c
    var_c = tl.maximum(var_c, 0.0)

    # ---- normalize with batch stats + affine ----
    rstd = 1.0 / tl.sqrt(var_c + eps)
    norm = (yf - mean_c) * rstd
    if has_affine:
        w = tl.load(W + pid)
        b = tl.load(B + pid)
        out = norm * w + b
    else:
        out = norm
    tl.store(OUT + offs * C + pid, out.to(OUT.dtype.element_ty), mask=mask)

    # ---- EMA update of running stats (identical to nn.BatchNorm1d train mode) ----
    rm = tl.load(RM + pid)
    rv = tl.load(RV + pid)
    new_rm = (1.0 - momentum) * rm + momentum * mean_c
    new_rv = (1.0 - momentum) * rv + momentum * var_c
    tl.store(RM + pid, new_rm)
    tl.store(RV + pid, new_rv)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super().__init__()
        self.in_features = in_features
        self.scaling_factor = float(scaling_factor)
        self.affine = bool(affine)
        self.eps = 1e-5
        self.momentum = 0.1
        self.register_buffer("running_mean", torch.zeros(in_features))
        self.register_buffer("running_var", torch.ones(in_features))
        if self.affine:
            self.register_parameter("weight", nn.Parameter(torch.ones(in_features)))
            self.register_parameter("bias", nn.Parameter(torch.zeros(in_features)))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x):
        x = x.contiguous()
        N, C = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE = triton.next_power_of_2(N)
        _leaky_relu_batchnorm_kernel[(C,)](
            x, out,
            self.weight, self.bias,
            self.running_mean, self.running_var,
            N, C,
            self.scaling_factor,
            self.eps,
            self.momentum,
            self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
