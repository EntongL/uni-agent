import torch
import triton
import triton.language as tl


@triton.jit
def _pool2d_max_then_avg_kernel(
    x_ptr,
    out_ptr,
    B, C, H, W,
    H_OUT, W_OUT,
):
    pid_bh = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    h = pid_bh // W_OUT
    w = pid_bh % W_OUT

    base = x_ptr + (pid_b * C + pid_c) * H * W

    mh = h * 2
    mw = w * 2

    # max_pool2d kernel_size=2 stride=2: max over 2x2 window at (mh, mw)
    p00 = tl.load(base + (mh + 0) * W + (mw + 0))
    p01 = tl.load(base + (mh + 0) * W + (mw + 1))
    p10 = tl.load(base + (mh + 1) * W + (mw + 0))
    p11 = tl.load(base + (mh + 1) * W + (mw + 1))
    mx = tl.maximum(tl.maximum(p00, p01), tl.maximum(p10, p11))

    # avg_pool2d kernel_size=2 stride=2 on pooled grid -> (h, w): mean of 4 pooled positions
    a00 = tl.load(base + (2 * h + 0) * W + (2 * w + 0))
    a01 = tl.load(base + (2 * h + 0) * W + (2 * w + 1))
    a10 = tl.load(base + (2 * h + 1) * W + (2 * w + 0))
    a11 = tl.load(base + (2 * h + 1) * W + (2 * w + 1))
    avg = (a00 + a01 + a10 + a11) * 0.25

    out = out_ptr + (pid_b * C + pid_c) * H_OUT * W_OUT + h * W_OUT + w
    tl.store(out, avg)


def _pool2d_pytorch(x):
    import torch.nn.functional as F
    x = F.max_pool2d(x, kernel_size=2, stride=2)
    x = F.avg_pool2d(x, kernel_size=2, stride=2)
    return x


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        B, C, H, W = x.shape
        H_OUT = H // 4
        W_OUT = W // 4
        out = torch.empty((B, C, H_OUT, W_OUT), device=x.device, dtype=x.dtype)

        if x.is_contiguous():
            grid = (H_OUT * W_OUT, B, C)
            _pool2d_max_then_avg_kernel[grid](x, out, B, C, H, W, H_OUT, W_OUT)
        else:
            out = _pool2d_pytorch(x)
        return out
