import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn2d_addcmul_kernel(
    X, Y, W, B,
    BLOCK_SIZE: tl.constexpr,
):
    # Per (batch, channel) row of an N x (C*HW) tensor: normalize with the
    # reference's per-trial (batch) mean/var (already folded into X by the
    # nn.BatchNorm2d call), apply the affine params, then out = y + y*y.
    pid = tl.program_id(0)
    n = tl.num_programs(1)  # HW
    base = X + pid.to(tl.int64) * n
    offs = tl.arange(0, BLOCK_SIZE)

    w = tl.load(W + pid)
    b = tl.load(B + pid)

    out_base = Y + pid.to(tl.int64) * n
    for start in range(0, n, BLOCK_SIZE):
        cur = start + offs
        cmask = cur < n
        y = tl.load(base + cur, mask=cmask, other=0.0)
        yn = y * w + b
        out = yn + yn * yn
        tl.store(out_base + cur, out, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        # Mirror the reference exactly: the BatchNorm2d module is the single
        # source of truth for weight/bias/running stats/momentum/eps and for
        # the per-trial (batch) mean/var computation. Calling it (as the
        # reference does) advances the running stats identically on every
        # forward call; only the final elementwise addcmul is done in Triton.
        self.batch_norm = nn.BatchNorm2d(num_features, eps, momentum, affine, track_running_stats)
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.batch_norm(x)  # same op sequence as the reference Model
        N, C, H, W = x.shape
        HW = H * W
        out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
        weight = self.batch_norm.weight
        bias = self.batch_norm.bias
        BLOCK_SIZE = 1024
        grid = (N * C, N)
        _bn2d_addcmul_kernel[grid](
            y, out, weight, bias,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
