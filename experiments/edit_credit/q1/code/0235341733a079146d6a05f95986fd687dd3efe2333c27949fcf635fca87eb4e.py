import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _adaptive_avgpool2d_relu_kernel(
    X, Y,
    C, H, W,
    OH, OW,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_oh = tl.program_id(1)
    pid_ow = tl.program_id(2)

    pid_n = pid_nc // C
    pid_c = pid_nc % C
    base = pid_nc * H * W

    h_start = (pid_oh * H) // OH
    h_end = ((pid_oh + 1) * H) // OH
    w_start = (pid_ow * W) // OW
    w_end = ((pid_ow + 1) * W) // OW

    hh = tl.arange(0, BH)
    ww = tl.arange(0, BW)
    h_mask = (h_start + hh) < h_end
    w_mask = (w_start + ww) < w_end

    ptrs = X + base + (h_start + hh)[:, None] * W + (w_start + ww)[None, :]
    vals = tl.load(ptrs, mask=h_mask[:, None] & w_mask[None, :], other=0.0).to(tl.float32)
    total = tl.sum(vals)
    count = (h_end - h_start) * (w_end - w_start)

    mean = total / count.to(tl.float32)
    mean = tl.maximum(mean, 0.0)

    out_idx = pid_nc * OH * OW + pid_oh * OW + pid_ow
    s_off = tl.arange(0, 1)
    tl.store(Y + out_idx + s_off, mean)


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

        max_h = (H + OH - 1) // OH
        max_w = (W + OW - 1) // OW
        BH = triton.next_power_of_2(max(1, max_h))
        BW = triton.next_power_of_2(max(1, max_w))
        grid = (N * C, OH, OW)
        _adaptive_avgpool2d_relu_kernel[grid](
            x, y, C, H, W, OH, OW, BH=BH, BW=BW,
        )
        return y
