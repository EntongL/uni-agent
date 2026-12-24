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

    # out[i,j,k] = clamp(x[si,sj,k]); dims 0 and 1 are rolled by s0 and s1.
    # For positive shifts this is MODE=0; MODE=1 handles negative shifts.
    if MODE == 0:
        si = (i - s0) % B
        sj = (j - s1) % W
    else:
        si = (i + s0) % B
        sj = (j + s1) % W

    offs = k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < W
    src = (si * H + sj) * W + offs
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
        out = torch.empty_like(x)
        mode = 0 if (s0 >= 0 and s1 >= 0) else 1
        _roll_kernel[grid](x, c, out, B, H, W, s0, s1, MODE=mode, BLOCK_SIZE=BS)
        return out
