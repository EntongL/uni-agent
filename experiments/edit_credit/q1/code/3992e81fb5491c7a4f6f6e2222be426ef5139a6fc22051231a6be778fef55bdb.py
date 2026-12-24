import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _where_roll_rows(x_ptr, out_ptr, N, H, W, sh0, sh1, cond, WBLOCK: tl.constexpr):
    # one program per (batch, row); gather a contiguous W-wide source segment
    #   out[n, h, w] = where(x[(n-sh0)%N, (h-sh1)%H, w] > cond, x[...], cond)
    pid = tl.program_id(0)
    n = pid // H
    h = pid % H

    in_n = (n - sh0) % N
    in_h = (h - sh1) % H

    offs = tl.arange(0, WBLOCK)
    mask = offs < W
    src = (in_n * H + in_h) * W + offs
    dst = (n * H + h) * W + offs

    x = tl.load(x_ptr + src, mask=mask, other=0.0)
    y = tl.where(x > cond, x, cond)
    tl.store(out_ptr + dst, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        out = torch.empty_like(x)
        N, H, W = x.shape
        grid = (N * H,)
        cond = self.condition_tensor.item()
        sh0 = int(self.shift[0]) % N
        sh1 = int(self.shift[1]) % H
        _where_roll_rows[grid](x, out, N, H, W, sh0, sh1, cond, WBLOCK=W)
        return out
