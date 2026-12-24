import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ceil_roll_kernel(X, OUT, C, H, W, BLOCK_SIZE: tl.constexpr):
    # 2D grid: (num_row_blocks over B*C*H rows, num_w_blocks). Each program
    # handles a tile of consecutive W lanes within a fixed (b, c, h_out).
    row_blk = tl.program_id(0)
    w_blk = tl.program_id(1)

    h_out = row_blk % H
    t = row_blk // H
    c = t % C
    b = t // C

    w_off = w_blk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    w_mask = w_off < W

    # source: out[b,c,h,w] = ceil_x[b,c,(h-1)%H,(w-2)%W]
    # add H / W before % to keep operands nonnegative under C-style integer %
    w_in = (w_off - 2 + W) % W
    h_in = (h_out - 1 + H) % H

    base_in = ((b * C + c) * H + h_in) * W
    src_ptrs = X + base_in + w_in
    val = tl.load(src_ptrs, mask=w_mask)
    val = tl.ceil(val)

    base_out = ((b * C + c) * H + h_out) * W
    dst_ptrs = OUT + base_out + w_off
    tl.store(dst_ptrs, val, mask=w_mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        B = shape[0]
        C = shape[1]
        H = shape[2]
        W = shape[3]
        out = torch.empty_like(x)

        BLOCK_SIZE = 128
        num_w_blocks = triton.cdiv(W, BLOCK_SIZE)
        num_row_blocks = B * C * H
        _ceil_roll_kernel[(num_row_blocks, num_w_blocks)](
            x, out, C, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
