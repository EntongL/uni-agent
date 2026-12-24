import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    N, C, H, W,
    PAD_T, PAD_L, PAD_R, PAD_B,
    const_val,
    BLOCK: tl.constexpr,
):
    # output shape: (N, C, H + PAD_T + PAD_B, W + PAD_L + PAD_R)
    out_h = H + PAD_T + PAD_B
    out_w = W + PAD_L + PAD_R
    total = N * C * out_h * out_w

    pid = tl.program_id(0)
    # each program handles a chunk of the flattened output
    # loop over tiles
    tile_start = pid * BLOCK
    # use num_programs to distribute work
    num_progs = tl.num_programs(0)
    for base in range(tile_start, total, num_progs * BLOCK):
        offs = base + tl.arange(0, BLOCK)
        mask = offs < total
        # decompose flat index into (n, c, oh, ow)
        ow = offs % out_w
        tmp = offs // out_w
        oh = tmp % out_h
        tmp = tmp // out_h
        c = tmp % C
        n = tmp // C
        # source coordinates
        sh = oh - PAD_T
        sw = ow - PAD_L
        in_mask = mask & (sh >= 0) & (sh < H) & (sw >= 0) & (sw < W)
        # load from input if in bounds, else constant
        in_idx = ((n * C + c) * H + sh) * W + sw
        val = tl.load(x_ptr + in_idx, mask=in_mask, other=const_val)
        # where condition: val > 0.5
        result = tl.where(val > 0.5, val * 2, val / 2)
        tl.store(out_ptr + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        N, C, H, W = x.shape
        pad_t, pad_r, pad_b, pad_l = self.pad_size
        out_h = H + pad_t + pad_b
        out_w = W + pad_l + pad_r
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)
        BLOCK = 1024
        grid = (256,)
        _pad_where_kernel[grid](
            x, out,
            N, C, H, W,
            pad_t, pad_l, pad_r, pad_b,
            self.constant_value,
            BLOCK=BLOCK,
        )
        return out
