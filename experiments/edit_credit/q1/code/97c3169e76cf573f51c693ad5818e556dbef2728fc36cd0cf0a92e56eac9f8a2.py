import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_kernel(x_ptr, out_ptr, cond,
                       B, H, W,
                       sh0, sh1,
                       BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ob = pid % B
    oh = (pid // B) % H
    ow = pid // (B * H)

    # torch.roll(x, s, d): out[o] = x[o - s]  (source index)
    ib = (ob - sh0) % B
    ih = (oh - sh1) % H

    row_start = (ib * H + ih) * W + ow * BLOCK
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row_start + offs)
    x = tl.where(x > cond, x, cond)
    tl.store(out_ptr + row_start + offs, x)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        out = torch.empty_like(x)
        cond = self.condition_tensor.item()
        sh0 = self.shift[0] % B
        sh1 = self.shift[1] % H
        BLOCK = 128
        grid = (B * H * W // BLOCK,)
        _where_roll_kernel[grid](x, out, cond, B, H, W, sh0, sh1, BLOCK=BLOCK)
        return out
