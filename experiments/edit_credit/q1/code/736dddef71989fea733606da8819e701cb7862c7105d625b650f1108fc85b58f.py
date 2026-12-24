import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr,
                       B, H, W,
                       c_val,
                       sh0, sh1,
                       BLOCK_SIZE: tl.constexpr):
    # output position (i, j, k)
    # source index after roll: src_i = (i - sh0) mod B, src_j = (j - sh1) mod W
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)

    src_i = (i - sh0) % B
    src_j = (j - sh1) % W

    offs = k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < W

    src_off = (src_i * H + j) * W + offs
    x = tl.load(x_ptr + src_off, mask=mask)
    y = tl.where(x > c_val, x, c_val)
    out_off = (i * H + j) * W + offs
    tl.store(out_ptr + out_off, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        c_val = self.condition_tensor.item() if torch.is_tensor(self.condition_tensor) else float(self.condition_tensor)
        sh0 = self.shift[0]
        sh1 = self.shift[1]
        BLOCK_SIZE = 128
        grid = (B, H, triton.cdiv(W, BLOCK_SIZE))
        _where_roll_kernel[grid](x, out, B, H, W, c_val, sh0, sh1, BLOCK_SIZE=BLOCK_SIZE)
        return out
