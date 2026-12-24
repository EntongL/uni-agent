import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pow_cat_kernel(
    x_ptr,
    out_ptr,
    N, C, H, W,
    BLOCK: tl.constexpr,
):
    # Each program handles a tile of the output (N, 2*C, H, W) flattened.
    # For an output channel c: c < C -> src channel c ; c >= C -> src channel c-C.
    # out[n, c, h, w] = x[n, c', h, w] ** 2
    pid = tl.program_id(0)
    num = tl.num_programs(0)

    total = N * 2 * C * H * W
    step = num * BLOCK

    for start in range(pid * BLOCK, total, step):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        rem = offs
        w = rem % W
        rem1 = rem // W
        h = rem1 % H
        rem2 = rem1 // H
        c = rem2 % (2 * C)
        n = rem2 // (2 * C)

        c_src = tl.where(c < C, c, c - C)
        src_idx = ((n * C + c_src) * H + h) * W + w
        val = tl.load(x_ptr + src_idx, mask=mask)
        sq = val * val
        tl.store(out_ptr + offs, sq, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, dilation, groups):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        out = torch.empty((N, 2 * C, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pow_cat_kernel[grid](
            x,
            out,
            N, C, H, W,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
