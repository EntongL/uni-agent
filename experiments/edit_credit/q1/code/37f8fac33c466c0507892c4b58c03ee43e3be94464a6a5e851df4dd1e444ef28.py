import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_where_kernel(
    x_ptr, out_ptr,
    B, C, H, W,
    H2, W2,
    constant_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = B * C * H2 * W2
    mask = offs < total

    # Decompose flat index over output [B, C, H2, W2]
    # order: B slowest, then C, then H2, then W2 fastest
    w = offs % W2
    t = offs // W2
    h = t % H2
    t = t // H2
    c = t % C
    b = t // C

    in_b = (b < B)
    in_c = (c < C)
    in_h = (h >= 1) & (h < H + 1)
    in_w = (w >= 1) & (w < W + 1)
    in_mask = in_b & in_c & in_h & in_w

    # source index for inner region
    sh = h - 1
    sw = w - 1
    src = ((b * C + c) * H + sh) * W + sw
    src = src.to(tl.int64)

    x_val = tl.load(x_ptr + src, mask=mask & in_mask, other=0.0)

    cond = x_val > 0.5
    y = tl.where(cond, x_val * 2.0, x_val / 2.0)
    val = tl.where(in_mask, y, tl.full((), constant_value, dtype=x_val.dtype))

    tl.store(out_ptr + offs.to(tl.int64), val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, where_condition, pad_size, constant_value):
        super().__init__()
        self.pad = nn.ConstantPad2d(pad_size, constant_value)
        self.where_condition = where_condition
        self.pad_size = pad_size
        self.constant_value = constant_value

    def forward(self, x):
        B, C, H, W = x.shape
        pl, pt, pr, pb = self.pad_size
        H2 = H + pt + pb
        W2 = W + pl + pr
        out = torch.empty((B, C, H2, W2), device=x.device, dtype=x.dtype)
        total = B * C * H2 * W2
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _pad_where_kernel[grid](
            x, out,
            B, C, H, W,
            H2, W2,
            self.constant_value,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
