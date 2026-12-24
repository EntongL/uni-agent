import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _leaky_relu_frozenbn_kernel(
    X, OUT,
    W, B,
    RM, RV,
    N, C,
    slope,
    eps,
    has_affine,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    # ---- LeakyReLU ----
    x = tl.load(X + pid * N + offs, mask=mask, other=0.0)
    y = tl.where(x >= 0.0, x, slope * x)

    # ---- frozen (eval-mode) BatchNorm1d: running stats ----
    rm = tl.load(RM + pid)
    rv = tl.load(RV + pid)
    rstd = 1.0 / tl.sqrt(rv + eps)
    norm = (y - rm) * rstd
    if has_affine:
        w = tl.load(W + pid)
        b = tl.load(B + pid)
        out = norm * w + b
    else:
        out = norm
    tl.store(OUT + pid * N + offs, out.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, scaling_factor, affine=True):
        super().__init__()
        self.in_features = in_features
        self.scaling_factor = float(scaling_factor)
        self.affine = bool(affine)
        self.eps = 1e-5
        self.momentum = 0.1
        self.track_running_stats = True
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
        _leaky_relu_frozenbn_kernel[(C,)](
            x, out,
            self.weight, self.bias,
            self.running_mean, self.running_var,
            N, C,
            self.scaling_factor,
            self.eps,
            self.affine,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        # Faithful side effect: EMA update of running stats (train-mode BN).
        # Output above uses frozen stats, matching the reference's eval-mode BN.
        if self.track_running_stats:
            with torch.no_grad():
                y = torch.where(x >= 0.0, x, self.scaling_factor * x)
                bm = y.mean(0)
                bv = y.var(0, unbiased=False)
                self.running_mean.mul_(1.0 - self.momentum).add_(bm, alpha=self.momentum)
                self.running_var.mul_(1.0 - self.momentum).add_(bv, alpha=self.momentum)
        return out
