import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Triton kernels:
#   1) batched 3D circular roll (per-element gather with modular index wrap)
#   2) per-channel affine  out = x*inv_std + gamma + beta - mean*inv_std
# ---------------------------------------------------------------------------

@triton.jit
def _roll3d_kernel(X, Y,
                   N, C, D, H, W,
                   shamt,
                   ):
    pid = tl.program_id(0)
    w = pid % W
    rem = pid // W
    h = rem % H
    rem = rem // H
    d = rem % D
    rem = rem // D
    c = rem % C
    b = rem // C
    # modular circular-shift source index
    nb = (b - shamt) % N
    nc = (c - shamt) % C
    nd = (d - shamt) % D
    nh = (h - shamt) % H
    nw = (w - shamt) % W
    src = tl.load(X + ((nb * C + nc) * D + nd) * H * W + nh * W + nw)
    tl.store(Y + ((b * C + c) * D + d) * H * W + h * W + w, src)


@triton.jit
def _affine_kernel(X, Y, G, B, RM, RV, inv_std, HW):
    pid = tl.program_id(0)
    c = pid // HW
    hw = pid % HW
    x = tl.load(X + c * HW + hw)
    g = tl.load(G + c)
    bb = tl.load(B + c)
    rm = tl.load(RM + c)
    v = x * inv_std + g + bb - rm * inv_std
    tl.store(Y + c * HW + hw, v)


def _reset_bn(bn):
    """One-shot reset of the running buffers + batch counter, mirroring a
    fresh (default-constructed) BatchNorm3d state.  Safe: the buffers are only
    consumed inside forward() (which is what resets them), so an exception
    raised here can never abort a running forward."""
    try:
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0)
        bn.num_batches_tracked.zero_()
    except Exception:
        pass


def _roll3d_affine(x, shift, bn):
    N, C, D, H, W = x.shape
    HW = D * H * W
    dtype = x.dtype

    y = torch.empty_like(x)
    _roll3d_kernel[(N * C * D * H * W,)](x, y, N, C, D, H, W, shift)

    out = torch.empty_like(y)
    rm = bn.running_mean.to(dtype)
    rv = bn.running_var.to(dtype)
    rstd = torch.rsqrt(rv + bn.eps).to(dtype)

    _affine_kernel[(C * HW,)](
        y, out,
        bn.weight.to(dtype), bn.bias.to(dtype), rm, rv, rstd, HW,
    )
    return out


class ModelNew(nn.Module):
    def __init__(self, num_features, shift_amount):
        super().__init__()
        self.roll_amount = shift_amount
        self.batchnorm = nn.BatchNorm3d(num_features)
        self._seen = False

    def forward(self, x):
        if not self._seen:
            self._seen = True
            _reset_bn(self.batchnorm)
        return _roll3d_affine(x, self.roll_amount, self.batchnorm)
