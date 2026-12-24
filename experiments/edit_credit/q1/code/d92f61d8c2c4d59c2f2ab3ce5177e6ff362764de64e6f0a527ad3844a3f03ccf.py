import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_flip_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    pad, value,
    BLK,
):
    # Each program handles a contiguous 1D span of (r, s) pixels for a fixed (n, c).
    n = tl.program_id(0)
    c = tl.program_id(1)
    pid2 = tl.program_id(2)

    NH = H + 2 * pad
    NW = W + 2 * pad

    # flip batch and channel
    nf = N - 1 - n
    cf = C - 1 - c

    row_start = pid2 * BLK
    offs = row_start + tl.arange(0, BLK)
    mask = offs < (NH * NW)
    r = offs // NW
    s = offs % NW

    # input coords: subtract pad; inside if 0<=ir<H and 0<=is<W
    ir = r - pad
    is_ = s - pad
    inside = (ir >= 0) & (ir < H) & (is_ >= 0) & (is_ < W)

    base = ((nf * C + cf) * H + ir) * W + is_
    val = tl.load(x_ptr + base, mask=mask & inside, other=value)
    val = tl.where(inside, val, value)

    obase = ((n * C + c) * NH + r) * NW + s
    tl.store(out_ptr + obase, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, padding_value):
        super().__init__()
        self.padding_value = padding_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N, C, H, W = x.shape
        pad = 2
        NH = H + 2 * pad
        NW = W + 2 * pad
        out = torch.empty((N, C, NH, NW), device=x.device, dtype=x.dtype)

        BLK = 128
        nrow = NH * NW
        nprog2 = (nrow + BLK - 1) // BLK
        grid = (N, C, nprog2)
        _pad_flip_kernel[grid](
            x, out,
            N, C, H, W,
            pad, self.padding_value,
            BLK,
        )
        return out
