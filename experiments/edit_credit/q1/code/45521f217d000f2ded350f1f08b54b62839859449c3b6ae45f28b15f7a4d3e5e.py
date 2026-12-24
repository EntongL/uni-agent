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
    BLOCK: tl.constexpr,
):
    # X: [H*W] (single image, C=1)
    # Out: [kH*kW, n_rows*n_cols]
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    r = pid // n_cols
    c = pid % n_cols

    # output spatial offset (row-major over n_rows*n_cols)
    pos = r * n_cols + c

    # source top-left pixel index
    base = r * W + c

    for i in range(kH):
        row_off = i * W
        for j in range(kW):
            idx = base + row_off + j
            x = tl.load(X + idx + rows)
            out_idx = (i * kW + j) * (n_rows * n_cols) + pos + rows
            tl.store(Out + out_idx, tl.cos(x))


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
            BLOCK = triton.next_power_of_2(max(1, total))
            # launch per image-channel (grid = N*C)
            _cos_unfold_kernel[(N * C,)](
                x, out, H, W, kH, kW, n_rows, n_cols,
                BLOCK=BLOCK, num_warps=4,
            )
        return out
