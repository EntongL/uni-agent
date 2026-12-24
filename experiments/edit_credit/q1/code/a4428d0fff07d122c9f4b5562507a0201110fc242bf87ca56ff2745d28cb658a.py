import torch
import torch.nn as nn
import triton
import triton.language as tl


def _next_pow2(v: int) -> int:
    v = int(v)
    if v <= 1:
        return 1
    r = 1
    while r < v:
        r *= 2
    return r


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


@triton.jit
def _adaptive_avgpool_relu_2d_kernel(
    X, Y,
    C, H, W, OH, OW,
    x_n, x_c, x_h, x_w,
    BH: tl.constexpr, BW: tl.constexpr,
):
    # 3D grid: (N, C, OH*OW). Decode oh/ow from pid2.
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid2 = tl.program_id(2)
    pid_oh = pid2 // OW
    pid_ow = pid2 % OW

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

    # Output contiguous (N, C, OH, OW): oidx = (n*C + c)*(OH*OW) + pid2
    oidx = (pid_n * C + pid_c) * (OH * OW) + pid2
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

        # Largest adaptive-pool bin edge length equals ceil(in / out).
        BH = _next_pow2(_ceil_div(H, OH))
        BW = _next_pow2(_ceil_div(W, OW))

        grid = (N, C, OH * OW)
        _adaptive_avgpool_relu_2d_kernel[grid](
            x, y,
            C, H, W, OH, OW,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            BH=BH, BW=BW,
        )
        return y


def get_inputs():
    x = torch.randn(16, 3, 256, 256)
    return [x]


def get_init_inputs():
    return [(16, 16)]
