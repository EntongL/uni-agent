import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, Y,
    N, C, H, W,
    OH, OW,
    BS: tl.constexpr,
):
    # pid -> one (oh, ow) output cell; loop over (n, c). Each program loads only
    # the exact adaptive pool region (masked, no OOB) and averages it, then
    # ReLU. The only on-chip tile is a flat 1D masked load of the pool region
    # (max 736 elems here -> ~2.9 KB), keeping the Ascend unified buffer small.
    pid = tl.program_id(0)
    oh = pid // OW
    ow = pid % OW

    dt = X.dtype.element_ty

    h_start = (oh * H) // OH
    h_end = ((oh + 1) * H) // OH
    w_start = (ow * W) // OW
    w_end = ((ow + 1) * W) // OW
    Hc = h_end - h_start
    Wc = w_end - w_start
    total = (Hc * Wc).to(dt)

    # 1D offsets covering the whole pool region (linear in the H*W plane)
    idx = tl.arange(0, BS)
    lin = idx - h_start * W - w_start
    h = lin // W
    w = lin - h * W
    mask = (h >= 0) & (h < Hc) & (w >= 0) & (w < Wc)

    for n in range(0, N):
        for c in range(0, C):
            base = (n * C + c) * H * W
            vals = tl.load(X + base + h_start * W + w_start + lin, mask=mask, other=0.0)
            mean = tl.sum(vals) / total
            mean = tl.maximum(mean, tl.zeros((), dtype=dt))
            out_idx = (n * C + c) * OH * OW + oh * OW + ow
            tl.store(Y + out_idx, mean)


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

        # max pool-region size across all cells (== max_h*max_w), padded to pow2
        max_h = (H + OH - 1) // OH
        max_w = (W + OW - 1) // OW
        BS = triton.next_power_of_2(max(1, max_h * max_w))

        grid = (OH * OW,)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, y, N, C, H, W, OH, OW, BS=BS,
        )
        return y
