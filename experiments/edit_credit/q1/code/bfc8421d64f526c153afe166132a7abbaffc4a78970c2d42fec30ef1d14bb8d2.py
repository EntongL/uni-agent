import torch
import torch.nn as nn
import triton
import triton.language as tl


def _next_pow2(v: int) -> int:
    v = max(1, int(v))
    r = 1
    while r < v:
        r *= 2
    return r


@triton.jit
def _adaptive_avgpool_relu_2d_kernel(
    X, Y,
    N, C, H, W, OH, OW,
    x_n, x_c, x_h, x_w,
    BH: tl.constexpr, BW: tl.constexpr,
):
    # One program per (n, c, oh, ow). 4D grid: (N, C, OH, OW)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    h0 = (pid_oh * H) // OH
    h1 = ((pid_oh + 1) * H) // OH
    w0 = (pid_ow * W) // OW
    w1 = ((pid_ow + 1) * W) // OW

    offs_h = h0 + tl.arange(0, BH)
    offs_w = w0 + tl.arange(0, BW)

    mh = (offs_h >= h0) & (offs_h < h1)
    mw = (offs_w >= w0) & (offs_w < w1)
    mask2d = mh[:, None] & mw[None, :]

    base = X + pid_n * x_n + pid_c * x_c
    ptrs = base + offs_h[:, None] * x_h + offs_w[None, :] * x_w
    vals = tl.load(ptrs, mask=mask2d, other=0.0)

    s = tl.sum(vals)
    cnt = tl.sum(mask2d.to(vals.dtype))
    avg = s / cnt
    avg = tl.maximum(avg, 0.0)

    # Output contiguous (N, C, OH, OW)
    oidx = ((pid_n * C + pid_c) * OH + pid_oh) * OW + pid_ow
    tl.store(Y + oidx, avg)


class ModelNew(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        if isinstance(output_size, (tuple, list)):
            self.oh = int(output_size[0])
            self.ow = int(output_size[1])
        else:
            self.oh = int(output_size)
            self.ow = int(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        OH, OW = self.oh, self.ow
        dev = x.device
        y = torch.empty((N, C, OH, OW), device=dev, dtype=x.dtype)

        # max block extents for this shape
        bh_list = [(((oh + 1) * H) // OH) - ((oh * H) // OH) for oh in range(OH)]
        bw_list = [(((ow + 1) * W) // OW) - ((ow * W) // OW) for ow in range(OW)]
        BH = _next_pow2(max(bh_list))
        BW = _next_pow2(max(bw_list))

        grid = (N, C, OH, OW)
        _adaptive_avgpool_relu_2d_kernel[grid](
            x, y,
            N, C, H, W, OH, OW,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            BH=BH, BW=BW,
        )
        return y


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [(16, 16)]
