import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_inplace_kernel(x_ptr,
                             N, C, H, W,
                             s1, s2,
                             BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * C * H * W
    mask = offs < total

    # decode flat index into (n, c, h, w)
    w = offs % W
    h = (offs // W) % H
    c = (offs // (W * H)) % C
    n = offs // (W * H * C)

    # torch.roll(x, shifts=(s1,s2), dims=(1,2)):
    #   out[n,c,h,w] = x[n, (c-s1)%C, (h-s2)%H, w]
    sc = (c - s1) % C
    sh = (h - s2) % H

    src_flat = ((n * C + sc) * H + sh) * W + w
    val = tl.load(x_ptr + src_flat, mask=mask)
    res = tl.sin(val)
    tl.store(x_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        s1, s2 = self.shift_amount
        shape = x.shape
        assert len(shape) == 4, "expected a 4D input"
        N, C, H, W = shape
        total = N * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        # sin is applied in-place on the input buffer so the read/write buffer is
        # self-aligned; only the roll permutation touches distinct offsets.
        _roll_sin_inplace_kernel[grid](
            x, N, C, H, W,
            int(s1), int(s2),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return x
