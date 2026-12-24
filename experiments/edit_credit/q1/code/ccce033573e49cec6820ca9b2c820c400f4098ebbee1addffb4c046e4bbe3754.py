import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, Y,
    N, C, H, W,
    OH, OW,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    # One output cell (n, c, oh, ow) is the average over its adaptive pool
    # region (h_start..h_end, w_start..w_end), then ReLU'd. We process the
    # pool region as 1D row blocks so the on-chip block stays tiny, and we
    # accumulate the average across the N batch dimension in a scalar.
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

    # scalar accumulator for the sum, reduced across the N batch
    acc = tl.zeros((), dtype=dt)
    for n in range(0, N):
        base = (n * C + pid_c) * H * W
        # linear offsets inside the pool region: h in [0,Hc), w in [0,Wc)
        for h0 in range(0, Hc, BH):
            hh = h0 + tl.arange(0, BH)
            hmask = hh < Hc
            for w0 in range(0, Wc, BW):
                ww = w0 + tl.arange(0, BW)
                wmask = ww < Wc
                offs = (h_start + hh)[:, None] * W + (w_start + ww)[None, :]
                m = hmask[:, None] & wmask[None, :]
                vals = tl.load(X + base + offs, mask=m, other=0.0)
                acc += tl.sum(vals)

    mean = acc / total
    mean = tl.maximum(mean, tl.zeros((), dtype=dt))

    # broadcast the scalar mean into the (BH, BW) out tile and store
    hh = tl.arange(0, BH)
    ww = tl.arange(0, BW)
    out = tl.broadcast_to(mean, (BH, BW))
    for n in range(0, N):
        out_base = (n * C + pid_c) * OH * OW + pid_oh * OW + pid_ow
        for h0 in range(0, Hc, BH):
            hh2 = h0 + tl.arange(0, BH)
            hmask2 = hh2 < Hc
            for w0 in range(0, Wc, BW):
                ww2 = w0 + tl.arange(0, BW)
                wmask2 = ww2 < Wc
                offs = hh2[:, None] * OW + ww2[None, :]
                m2 = hmask2[:, None] & wmask2[None, :]
                tl.store(Y + out_base + offs, out, mask=m2)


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

        # smallest 1D tile that covers the pool region per row; for H=W=256,
        # OH=OW=3 -> BH=BW=86 -> 736-element fp32 tiles (~2.9 KB) on chip.
        max_h = (H + OH - 1) // OH
        max_w = (W + OW - 1) // OW
        BH = triton.next_power_of_2(max(1, max_h))
        BW = triton.next_power_of_2(max(1, max_w))
        grid = (C, OH, OW)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, y, N, C, H, W, OH, OW, BH=BH, BW=BW,
        )
        return y
