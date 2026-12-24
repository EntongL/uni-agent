import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, Y,
    N, C, H, W,
    OH, OW,
):
    # One output cell (n, c, oh, ow) is the mean over its adaptive pool region
    # (h_start..h_end, w_start..w_end), then ReLU'd. To keep the on-chip unified
    # buffer tiny on Ascend, we use fully scalar inner loops: every tl.load and
    # tl.store is a single element, so no vector tile is ever buffered.
    pid_c = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    dt = X.dtype.element_ty

    h_start = (pid_oh * H) // OH
    h_end = ((pid_oh + 1) * H) // OH
    w_start = (pid_ow * W) // OW
    w_end = ((pid_ow + 1) * W) // OW
    Hc = h_end - h_start
    Wc = w_end - w_start
    total = (Hc * Wc).to(dt)

    # Accumulate the sum across the whole pool region in a scalar.
    acc = tl.zeros((), dtype=dt)
    for n in range(0, N):
        base = (n * C + pid_c) * H * W
        for h in range(h_start, h_end):
            row_base = base + h * W
            for w in range(w_start, w_end):
                acc += tl.load(X + row_base + w)

    mean = acc / total
    mean = tl.maximum(mean, tl.zeros((), dtype=dt))

    # Store the same scalar mean into every (n, oh, ow) cell for this (c).
    for n in range(0, N):
        out_base = (n * C + pid_c) * OH * OW + pid_oh * OW + pid_ow
        tl.store(Y + out_base, mean)


class ModelNew(nn.Module):
    def __init__(self, in_channels, kernel_size):
        super().__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.kernel_size

        y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)

        grid = (C, OH, OW)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, y, N, C, H, W, OH, OW,
        )
        return y
