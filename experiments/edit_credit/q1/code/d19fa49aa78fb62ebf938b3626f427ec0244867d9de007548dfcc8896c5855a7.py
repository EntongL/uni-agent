import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, c_ptr, out_ptr,
                       B, H, W,
                       sh0, sh1,
                       BLOCK_SIZE: tl.constexpr):
    # output position (i, j, k)
    # torch.roll with positive shift: out[n] = x[(n + shift) % N]
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)

    c_val = tl.load(c_ptr)

    src_i = (i + sh0) % B
    src_j = (j + sh1) % W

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
        c = self.condition_tensor
        if not torch.is_tensor(c):
            c = torch.tensor(float(c))
        else:
            c = c.reshape(())
        sh0 = self.shift[0]
        sh1 = self.shift[1]
        BLOCK_SIZE = 128
        grid = (B, H, triton.cdiv(W, BLOCK_SIZE))
        _where_roll_kernel[grid](x, c, out, B, H, W, sh0, sh1, BLOCK_SIZE=BLOCK_SIZE)
        return out
