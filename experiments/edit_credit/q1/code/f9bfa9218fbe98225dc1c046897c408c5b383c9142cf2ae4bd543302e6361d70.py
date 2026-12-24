import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_cat_kernel(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    x_ch, c1, c2, total, hw,
    TILE: tl.constexpr,
):
    # Each program handles one (batch, channel) column.
    # x has shape [B, x_ch, H, W]; out has shape [B, total, H, W].
    # channels [0, x_ch): out = x / divisor
    # channels [x_ch, x_ch+c1): out = t1[col - x_ch]
    # channels [x_ch+c1, total): out = t2[col - (x_ch+c1)]
    b = tl.program_id(0)
    c = tl.program_id(1)

    hw_off = tl.arange(0, TILE)
    mask = hw_off < hw

    if c < x_ch:
        # read x[b, c, :, :]
        src = x_ptr + ((b * x_ch + c) * hw) + hw_off
        vals = tl.load(src, mask=mask)
    elif c < x_ch + c1:
        # broadcast t1[c - x_ch]
        val = tl.load(t1_ptr + (c - x_ch))
        vals = tl.full([TILE], val, dtype=x_ptr.dtype.element_ty)
    else:
        # broadcast t2[c - (x_ch + c1)]
        val = tl.load(t2_ptr + (c - x_ch - c1))
        vals = tl.full([TILE], val, dtype=x_ptr.dtype.element_ty)

    dst = out_ptr + ((b * total + c) * hw) + hw_off
    tl.store(dst, vals, mask=mask)


@triton.jit
def _div_cat_main(
    x_ptr, t1_ptr, t2_ptr, out_ptr,
    batch, x_ch, c1, c2, total, hw, divisor,
    TILE: tl.constexpr,
):
    # Fixed grid of 256 programs; loop over (batch, channel) with num_programs(0).
    total_cols = batch * total
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for idx in range(pid, total_cols, nprog):
        b = idx // total
        c = idx % total
        hw_off = tl.arange(0, TILE)
        mask = hw_off < hw
        if c < x_ch:
            src = x_ptr + ((b * x_ch + c) * hw) + hw_off
            vals = tl.load(src, mask=mask) / divisor
        elif c < x_ch + c1:
            val = tl.load(t1_ptr + (c - x_ch))
            vals = tl.full([TILE], val, dtype=x_ptr.dtype.element_ty)
        else:
            val = tl.load(t2_ptr + (c - x_ch - c1))
            vals = tl.full([TILE], val, dtype=x_ptr.dtype.element_ty)
        dst = out_ptr + ((b * total + c) * hw) + hw_off
        tl.store(dst, vals, mask=mask)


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
        # tile size >= hw, power of two
        TILE = max(16, triton.next_power_of_2(hw))
        grid = (256,)
        _div_cat_main[grid](
            x_flat, self.tensor1, self.tensor2, out,
            batch, x_ch, c1, c2, total, hw, self.divisor,
            TILE=TILE,
        )
        return out
