import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _flip_triu_kernel(
    x_ptr, out_ptr,
    n1, n2, n3, n4,
    d1, d2,
    BLOCK: tl.constexpr,
):
    # 4D tensor [b, c, h, w]. Flip along dims d1, d2 then triu on (h, w).
    # torch.triu keeps elements on/above the diagonal: for (row=h, col=w) keep w >= h.
    # The triu mask is applied at the output (flipped) position (h, w).
    # Fixed grid of 256 programs; each loops over tiles with tl.num_programs.

    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    total = n1 * n2 * n3 * n4

    for start in range(pid * BLOCK, total, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < total

        # Decompose linear index into (b, c, h, w)
        w = offs % n4
        tmp = offs // n4
        h = tmp % n3
        tmp = tmp // n3
        c = tmp % n2
        b = tmp // n2

        # Flipped source coordinates
        c_s = tl.where((d1 == 1) | (d2 == 1), n2 - 1 - c, c)
        h_s = tl.where((d1 == 2) | (d2 == 2), n3 - 1 - h, h)
        w_s = tl.where((d1 == 3) | (d2 == 3), n4 - 1 - w, w)

        src = b * (n2 * n3 * n4) + c_s * (n3 * n4) + h_s * n4 + w_s
        x = tl.load(x_ptr + src, mask=mask, other=0.0)

        # triu mask applied at the output (flipped) position (h, w): keep w >= h
        triu_mask = (w >= h) & mask
        x = tl.where(triu_mask, x, 0.0)

        tl.store(out_ptr + offs, x, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, batch_size, channels, height, width):
        super().__init__()
        self.batch_size = batch_size
        self.channels = channels
        self.height = height
        self.width = width

    def forward(self, x, dim1, dim2):
        out = torch.empty_like(x)
        n1, n2, n3, n4 = x.shape
        total = n1 * n2 * n3 * n4
        BLOCK = 1024
        grid = (256,)
        _flip_triu_kernel[grid](
            x, out,
            n1, n2, n3, n4,
            dim1, dim2,
            BLOCK=BLOCK,
            num_warps=4,
        )
        return out
