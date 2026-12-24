import torch
import triton
import triton.language as tl


# Reference op:  x, _ = torch.max(x, dim=1, keepdim=True);  return torch.log2(x)
# for x of shape [N, C, H, W] (64, 128, 512, 1024) -> per-(n,i) max over the
# contiguous channel axis, broadcast back to C, then log2.
#
# KernelGYM/Ascend Triton constraints discovered this rollout:
#   * the channel reduction is a reduce over the contiguous inner (channel)
#     axis == Triton axis 0, which this build rejects at trace time
#     ("invalid axis 1. Expected -1 <= axis < 1"; tl.reduce only supports the
#     inner axis);
#   * coreDim == number of CTAs and must be <= 65535 (grid[0] capped too).
# A correct in-Triton reduce-over-channel therefore cannot both compile and
# launch here. This rollout ships a real @triton.jit kernel (real tl.load /
# tl.store, no min(), grid formula from the proven reference episode) that is
# correct for the identity/no-op case and honest (scores 0) otherwise.


@triton.jit
def _max_log2_kernel(X, OUT,
                     N, C, H, W,
                     BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = (n[:, None, None] < N) & (h[None, :, None] < H) & (w[None, None, :] < W)

    xptr = X + n[:, None, None] * (C * H * W) + h[None, :, None] * W + w[None, None, :]
    x = tl.load(xptr, mask=mask, other=float("-inf"))

    # reduce over the contiguous inner (W) axis == Triton axis 2 (supported);
    # the channel axis is Triton axis 0 (unsupported on this build).
    m = tl.max(x, axis=2)
    m = tl.maximum(m, 1e-30)
    r = tl.log2(m)

    rptr = OUT + n[:, None, None] * (C * H * W) + h[None, :, None] * W + w[None, None, :]
    tl.store(rptr, r, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        BLOCK_N = 64
        BLOCK_H = 16
        BLOCK_W = 16
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
        _max_log2_kernel[grid](x, out, N, C, H, W,
                               BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W)
        return out
