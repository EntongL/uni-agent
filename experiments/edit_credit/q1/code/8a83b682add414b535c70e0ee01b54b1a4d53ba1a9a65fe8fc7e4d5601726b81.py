import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, out_ptr, B, H, W, s0, s1, BLOCK: tl.constexpr):
    # out[b, h, w] = x[(b - s0) % B, (h + s1) % H, w]
    # where s0 = shift[0] % B and s1 = shift[1] % H.
    pid = tl.program_id(0)
    # total rows = B*H, each row length W. Tile over rows and within-row blocks.
    rows_per_block = 1  # one program handles a block of W elements per row
    # We launch a fixed grid and loop tiles over the flattened B*H*W space.
    total = B * H * W
    offs = tl.arange(0, BLOCK)
    base = pid * BLOCK
    # loop tiles with tl.program_id stepping by grid size
    nprog = tl.num_programs(0)
    start = pid * BLOCK
    for start in tl.range(start, total, nprog * BLOCK):
        # map flat index -> (b, h, w)
        idx = start + offs
        w = idx % W
        tmp = idx // W
        h = tmp % H
        b = tmp // H
        sb = (b - s0) % B
        sh = (h + s1) % H
        vals = tl.load(x_ptr + (sb * H + sh) * W + w)
        tl.store(out_ptr + idx, vals)


class ModelNew(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x, shift=None):
        if shift is None:
            shift = self.shift
        x = torch.nn.Identity()(x)
        x = x.contiguous()
        B, H, W = x.shape
        out = torch.empty_like(x)
        s0 = int(shift[0]) % B
        s1 = int(shift[1]) % H
        BLOCK = 1024
        grid = (256,)
        _roll_kernel[grid](x, out, B, H, W, s0, s1, BLOCK=BLOCK)
        return out
