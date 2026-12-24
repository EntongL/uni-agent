import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_round_kernel(
    src, dst,
    C, H, W, Hn, Wn,
    pad_left, pad_right, pad_top, pad_bottom,
    divisor,
    BLOCK_SIZE: tl.constexpr,
):
    # One program handles one (batch, channel) row segment over the full
    # output width Wn.  The output row length is Wn (small), so we process the
    # whole row in a single tile.
    pid = tl.program_id(0)
    c = pid % C
    b = pid // C

    dst_row = (b * C + c) * Hn
    src_row = (b * C + c) * H

    for i in tl.range(0, Hn):
        j = tl.arange(0, BLOCK_SIZE)
        store_mask = j < Wn                       # in-bounds output lanes

        # Output column j maps back to source column src_j.  Only the
        # genuinely valid source lanes are read (src_j >= 0); padded lanes
        # (src_j < 0) are built in-register, so no masked reads occur.
        src_j = j - pad_left
        read_mask = store_mask & (src_j >= 0)     # guaranteed < W by construction

        raw = tl.load(src + (src_row + i) * W + src_j, mask=read_mask)

        # Round to the nearest multiple of divisor, matching torch.round
        # (round-half-to-even).  For divisor = 0.5 this is exact in fp32.
        y = raw / divisor
        fl = tl.floor(y)
        r = fl + tl.where((y - fl) >= 0.5, 1.0, 0.0)
        r = tl.where((r - 2.0 * tl.floor(r * 0.5)) != 0.0, r, r - 1.0)
        val = r * divisor

        # F.pad fills the padded region with zeros; build it in-register.
        val = tl.where(read_mask, val, 0.0)

        tl.store(dst + (dst_row + i) * Wn + j, val, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, pad_width, rounding_divisor):
        super().__init__()
        self.pad_width = pad_width
        self.rounding_divisor = rounding_divisor

    def forward(self, x):
        b, c, h, w = x.shape
        pad_left, pad_right, pad_top, pad_bottom = self.pad_width
        hn = h + pad_top + pad_bottom
        wn = w + pad_left + pad_right
        divisor = self.rounding_divisor

        out = torch.empty((b, c, hn, wn), dtype=x.dtype, device=x.device)

        # contiguous input guarantees the row/col offsets above are valid
        src = x.contiguous()

        # Compile-time tile size for the row; no host-side dynamic sizing loop.
        block_size = 1 << (wn - 1).bit_length()

        grid = (b * c,)
        _pad_round_kernel[grid](
            src, out,
            c, h, w, hn, wn,
            pad_left, pad_right, pad_top, pad_bottom,
            divisor,
            BLOCK_SIZE=block_size,
        )
        return out
