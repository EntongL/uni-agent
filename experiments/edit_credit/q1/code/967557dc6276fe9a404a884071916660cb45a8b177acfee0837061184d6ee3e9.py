import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_scatter_kernel(
    in_ptr, idx_ptr, src_ptr, out_ptr,
    B, C, H, W,
    HW,          # H * W
    CHW,         # C * H * W
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)

    # Decompose flattened input linear index i -> (b, c, h, w) for shape (B, C, H, W)
    w = offs % W
    rem = offs // W
    h = rem % H
    bh = rem // H          # b * C + c
    c = bh % C
    b = bh // C

    # input[i] is directly at linear index offs (contiguous (B,C,H,W))
    in_val = tl.load(in_ptr + offs)
    ceiled = tl.ceil(in_val)

    # index / src live at shape (B, 1, H, W); linear offset = b*HW + h*W + w
    iso = b * HW + h * W + w
    ix = tl.load(idx_ptr + iso)
    sv = tl.load(src_ptr + iso)

    # scatter along dim=1: out[b, index[b,0,h,w], h, w] = src[b,0,h,w]
    hit = (ix.to(tl.int32) == c)
    res = tl.where(hit, sv, ceiled)

    tl.store(out_ptr + offs, res)


class ModelNew(nn.Module):
    def __init__(self, input_shape, dim, index_shape, src_shape):
        super().__init__()
        self.dim = dim
        self._B, self._C, self._H, self._W = input_shape
        self._HW = self._H * self._W
        self._CHW = self._C * self._HW

    def forward(self, input, index, src):
        B, C, H, W = input.shape
        HW = H * W
        CHW = C * HW
        numel = B * CHW

        out = torch.empty_like(input)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(numel, BLOCK_SIZE),)
        _ceil_scatter_kernel[grid](
            input, index, src, out,
            B, C, H, W,
            HW, CHW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
