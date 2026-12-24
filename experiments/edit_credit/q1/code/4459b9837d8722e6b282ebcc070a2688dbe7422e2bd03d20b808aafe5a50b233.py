import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_scatter_kernel(
    in_ptr, idx_ptr, src_ptr, out_ptr,
    B, C, H, W, HW, CHW, BHW,
    total,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # Decompose linear output index (B, C, H, W) contiguous.
    w = offs % W
    rem = offs // W
    h = rem % H
    rem2 = rem // H
    c = rem2 % C
    b = rem2 // C

    # in_ptr is (B, C, H, W) contiguous -> same linear index offs.
    in_val = tl.load(in_ptr + offs, mask=mask)
    in_val = tl.ceil(in_val)

    # index / src are (B, 1, H, W) contiguous -> linear b*HW + h*W + w
    bhw_idx = b * HW + h * W + w
    idx_val = tl.load(idx_ptr + bhw_idx, mask=mask)
    src_val = tl.load(src_ptr + bhw_idx, mask=mask)

    # out[b,c,h,w] = src[b,0,h,w] if c == index[b,0,h,w] else ceil(input)
    hit = (c.to(idx_val.dtype) == idx_val)
    res = tl.where(hit, src_val, in_val)

    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim, index_shape, src_shape):
        super().__init__()
        self.dim = dim

    def forward(self, input, index, src):
        B, C, H, W = input.shape
        HW = H * W
        CHW = C * H * W
        BHW = B * HW
        total = B * C * H * W

        out = torch.empty_like(input)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _ceil_scatter_kernel[grid](
            input, index, src, out,
            B, C, H, W, HW, CHW, BHW,
            total,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
