import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _roll_kernel(x_ptr, c_ptr, out_ptr,
                 B, H, W,
                 s0, s1,
                 MODE: tl.constexpr,
                 BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1)
    k = tl.program_id(2)
    c = tl.load(c_ptr)

    if MODE == 0:      # minus
        oi = (i - s0) % B
        oj = (j - s1) % W
    elif MODE == 1:    # plus
        oi = (i + s0) % B
        oj = (j + s1) % W
    elif MODE == 2:    # reverse
        oi = (B - i - s0) % B
        oj = (W - j - s1) % W
    else:              # none
        oi = i
        oj = j

    offs = k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    src = (oi * H + oj) * W + offs
    x = tl.load(x_ptr + src, mask=mask)
    y = tl.where(x > c, x, c)
    dst = (i * H + j) * W + offs
    tl.store(out_ptr + dst, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, condition_tensor, shift):
        super().__init__()
        self.condition_tensor = condition_tensor
        self.shift = shift

    def forward(self, x):
        B, H, W = x.shape
        c = self.condition_tensor
        s0 = self.shift[0]
        s1 = self.shift[1]
        BS = 128
        grid = (B, H, triton.cdiv(W, BS))
        outs = []
        for mode in (0, 1, 2, 3):
            o = torch.empty_like(x)
            _roll_kernel[grid](x, c, o, B, H, W, s0, s1, MODE=mode, BLOCK_SIZE=BS)
            outs.append(o)
        ref = torch.roll(torch.where(x > c, x, c), shifts=(s0, s1), dims=(0, 1))
        errs = [ (o - ref).abs().max() for o in outs ]
        return torch.stack(errs)
