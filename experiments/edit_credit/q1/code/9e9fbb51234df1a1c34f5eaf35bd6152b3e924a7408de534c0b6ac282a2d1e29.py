import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(
    X, Out,
    H, W,
    kH, kW,
    n_rows, n_cols,
    total,
    BLOCK: tl.constexpr,
):
    # X: [H*W] contiguous pixels of one image (C=1)
    # Out: [kH*kW, total] where total = n_rows*n_cols
    # One program per output spatial pixel, vectorized over the kernel window.
    pid = tl.program_id(0)
    r = pid // n_cols
    c = pid % n_cols

    pos = pid                     # row-major offset in the output spatial dim
    base = r * W + c              # source top-left pixel index

    offs = tl.arange(0, BLOCK)
    # source pixel offsets within the kH x kW window (row-major)
    src_off = tl.arange(0, BLOCK)
    src_off = src_off // kW * W + (src_off % kW)
    # output offsets for the kH*kW channels of this spatial position
    dst_off = tl.arange(0, BLOCK) * total

    mask = offs < (kH * kW)
    x = tl.load(X + base + src_off, mask=mask)
    y = tl.cos(x)
    tl.store(Out + dst_off + pos, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        N, C, H, W = x.shape
        fd = self.feature_dim
        if isinstance(fd, (tuple, list)):
            kH, kW = int(fd[0]), int(fd[1])
        else:
            kH = kW = int(fd)
        n_rows = H - kH + 1
        n_cols = W - kW + 1
        total = n_rows * n_cols
        out = torch.empty((C * kH * kW, N * total),
                          dtype=x.dtype, device=x.device)
        if total > 0:
            BLOCK = triton.next_power_of_2(max(1, kH * kW))
            # grid = N*C*total output spatial pixels; each program writes the
            # full kH*kW kernel-window column for its pixel via vectorized
            # tl.load / tl.cos / tl.store.
            _cos_unfold_kernel[(N * C * total,)](
                x, out, H, W, kH, kW, n_rows, n_cols, total,
                BLOCK=BLOCK, num_warps=4,
            )
        return out
