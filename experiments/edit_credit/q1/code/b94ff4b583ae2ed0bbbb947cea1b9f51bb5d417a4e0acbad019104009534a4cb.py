import torch
import torch.nn as nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Fused kernel: PReLU(x, per-channel weight) followed by max along channel dim.
#
# Input  x : [B, C, H, W]   contiguous
# Weight w: [C]             contiguous
# Output y: [B, H, W]
#
# For each (b, h, w) output element we scan all C channels:
#   v = x[b,c,h,w]
#   prelu = v  if v >= 0 else v * w[c]
#   y[b,h,w] = max over c of prelu
#
# Grid: (B*H*W,).  Each program handles one spatial pixel across all channels
# using a 2D (C x TILE_HW) block and a tl.max reduce.  A 2D block keeps the
# channel axis contiguous in memory (good coalescing) and avoids any
# per-program loop over channels.
# ---------------------------------------------------------------------------


@triton.jit
def _fused_prelu_max_kernel(
    x_ptr, w_ptr, y_ptr,
    C, H, W, HW,
    TILE_HW: tl.constexpr,
):
    pid = tl.program_id(0)

    b = pid // HW
    r = pid % HW
    h = r // W
    w = r % W

    c_off = tl.arange(0, C)
    hw_off = tl.arange(0, TILE_HW)

    # x[b, c, h, w]  ;  channel stride = H*W = HW
    #   linear = b*(C*HW) + c*HW + (h*W + w) + (hw_off - (h*W + w))
    base_hw = h * W + w
    base = b * (C * HW) + c_off * HW + (base_hw - hw_off)

    xblk = tl.load(x_ptr + base[:, None] + hw_off[None, :])   # [C, TILE_HW]

    wblk = tl.load(w_ptr + c_off)                             # [C]
    wblk = wblk[:, None]

    prelu = tl.where(xblk >= 0.0, xblk, xblk * wblk)          # [C, TILE_HW]

    # reduce over the channel (axis 0) -> [TILE_HW]
    prelu_max = tl.max(prelu, 0)

    # the element at hw_off == base_hw is the requested pixel
    sel = (hw_off == base_hw)
    val = tl.sum(tl.where(sel, prelu_max, 0.0))

    tl.store(y_ptr + pid, val)


def _launch_prelu_max(x, weight, y, B, C, H, W):
    HW = H * W
    N = B * HW
    if N == 0:
        return

    TILE_HW = max(triton.next_power_of_2(W), 16)
    while TILE_HW < H * W:
        TILE_HW *= 2

    _fused_prelu_max_kernel[(N,)](
        x, weight, y,
        C, H, W, HW,
        TILE_HW=TILE_HW,
        num_warps=4,
    )


class ModelNew(nn.Module):
    def __init__(self, num_parameters):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.ones(num_parameters, dtype=torch.float32))

    def forward(self, x):
        weight = self.weight.to(x.dtype)

        if x.dim() != 4:
            x = x.reshape(1, 1, *x.shape)

        B, C, H, W = x.shape
        y = torch.empty((B, H, W), dtype=x.dtype, device=x.device)

        if x.numel() == 0 or y.numel() == 0:
            return y

        if x.stride(3) == 1 and x.stride(2) == W and x.stride(1) == H * W:
            x2 = x
        else:
            x2 = x.contiguous()

        _launch_prelu_max(x2, weight, y, B, C, H, W)
        return y
