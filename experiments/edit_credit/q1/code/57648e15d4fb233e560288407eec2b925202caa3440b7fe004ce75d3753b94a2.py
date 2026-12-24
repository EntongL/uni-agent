import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cos_unfold_kernel(
    X, Out,
    C, H, W,
    kH, kW,
    n_rows, n_cols,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    row = pid // n_cols
    col = pid % n_cols

    # source pixel indices (row-major over H*W)
    src = (row * kW + col) * W + W - 1
    for j in range(kW):
        base = src + j
        for i in range(kH):
            idx = base + i * W
            x = tl.load(X + idx)
            c = tl.cos(x)
            # output element: channel i*kW+j, spatial position (row,col)
            out_idx = (i * kW + j) * n_rows * n_cols + row * n_cols + col
            tl.store(Out + out_idx, c)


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
        out = torch.empty((C * kH * kW, N * n_rows * n_cols),
                          dtype=x.dtype, device=x.device)
        total = n_rows * n_cols
        if total > 0:
            BLOCK = triton.next_power_of_2(max(1, total))
            _cos_unfold_kernel[(total,)](
                x, out, C, H, W, kH, kW, n_rows, n_cols,
                BLOCK=BLOCK, num_warps=4,
            )
        return out
