import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_main(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    batch, x_ch, c1, c2, total, hw, divisor,
    TILE: tl.constexpr,
):
    # Fixed grid of 256 programs; loop over (batch, channel) with num_programs(0).
    # Within each column, tile the HW dimension in chunks of TILE.
    total_cols = batch * total
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for idx in range(pid, total_cols, nprog):
        b = idx // total
        c = idx % total
        if c < x_ch:
            base_src = x_ptr + (b * x_ch + c) * hw
            base_dst = out_ptr + (b * total + c) * hw
            for off in range(0, hw, TILE):
                hw_off = off + tl.arange(0, TILE)
                mask = hw_off < hw
                vals = tl.load(base_src + hw_off, mask=mask) / divisor
                tl.store(base_dst + hw_off, vals, mask=mask)
        elif c < x_ch + c1:
            val = tl.load(t1_ptr + (c - x_ch))
            base_dst = out_ptr + (b * total + c) * hw
            for off in range(0, hw, TILE):
                hw_off = off + tl.arange(0, TILE)
                mask = hw_off < hw
                vals = tl.full([TILE], val, dtype=out_ptr.dtype.element_ty)
                tl.store(base_dst + hw_off, vals, mask=mask)
        else:
            val = tl.load(t2_ptr + (c - x_ch - c1))
            base_dst = out_ptr + (b * total + c) * hw
            for off in range(0, hw, TILE):
                hw_off = off + tl.arange(0, TILE)
                mask = hw_off < hw
                vals = tl.full([TILE], val, dtype=out_ptr.dtype.element_ty)
                tl.store(base_dst + hw_off, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        batch, x_ch, H, W = x.shape
        total = self.channels
        c1 = self.tensor1.shape[0]
        c2 = self.tensor2.shape[0]
        hw = H * W
        out = torch.empty((batch, total, H, W), dtype=x.dtype, device=x.device)
        x_flat = x.reshape(batch, x_ch, hw)
        TILE = 4096
        grid = (256,)
        _div_cat_main[grid](
            x_flat, self.tensor1, self.tensor2, out,
            batch, x_ch, c1, c2, total, hw, self.divisor,
            TILE=TILE,
        )
        return out
