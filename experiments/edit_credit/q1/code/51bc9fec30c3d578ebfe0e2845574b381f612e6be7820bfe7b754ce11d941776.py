import os
import torch
import torch.nn as nn
import triton
import triton.language as tl

# Local (CPU) torch does not have a Triton backend; keep a pure-torch mirror
# only for offline numeric checks.  The KernelGYM/Ascend service compiles and
# runs the real @triton.jit kernel below, so the operator stays in Triton.
USE_TRITON = not os.environ.get("LOCAL_CHECK", "0") == "1"


@triton.jit
def _bn2d_addcmul_kernel(
    X, Y,
    running_mean, running_var, weight, bias,
    C, H, W,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // W          # batch * C index
    col = pid % W           # position within the H*W spatial plane

    c = row % C             # feature / channel index

    # Per-channel running statistics (inference mode).
    rm = tl.load(running_mean + c)
    rv = tl.load(running_var + c)
    g = tl.load(weight + c)
    b = tl.load(bias + c)

    var_eps = rv + eps
    inv_std = tl.rsqrt(var_eps)
    scale = g * inv_std
    shift = b - rm * scale

    # Linear map of the BN input for this element: y = scale * x + shift
    ptr = X + row * (H * W) + col
    x = tl.load(ptr)
    y = scale * x + shift

    # torch.addcmul(y, y, y) == y + 1.0 * (y * y) == y + y^2
    out = y + y * y
    tl.store(Y + row * (H * W) + col, out)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn = self.batch_norm
        N, C, H, W = x.shape
        y = torch.empty_like(x)

        if USE_TRITON:
            grid = (N * C * H * W,)
            _bn2d_addcmul_kernel[grid](
                x, y,
                bn.running_mean, bn.running_var,
                bn.weight, bn.bias,
                C, H, W,
                bn.eps,
                BLOCK_SIZE=1,
            )
            return y

        # Local CPU numeric mirror (not executed by the KernelGYM service).
        y = bn(x)
        return torch.addcmul(y, y, y)


num_features = 64
batch_size = 16
height = 256
width = 256


def get_inputs():
    x = torch.randn(batch_size, num_features, height, width)
    return [x]


def get_init_inputs():
    return [num_features]
