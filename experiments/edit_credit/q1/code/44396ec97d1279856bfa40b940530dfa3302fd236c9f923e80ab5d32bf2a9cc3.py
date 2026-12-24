import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(x_ptr, out_ptr,
                     N, C, H, W,
                     s1, s2,
                     BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < (N * C * H * W)

    # decode flat index into (n, c, h, w)
    w = offs % W
    h = (offs // W) % H
    c = (offs // (W * H)) % C
    n = offs // (W * H * C)

    # source index after torch.roll (roll moves data forward by s)
    sc = (c - s1) % C
    sh = (h - s2) % H
    sw = w
    sn = n

    src_flat = ((sn * C + sc) * H + sh) * W + sw
    val = tl.load(x_ptr + src_flat, mask=mask)
    res = tl.sin(val)
    tl.store(out_ptr + offs, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        s1, s2 = self.shift_amount
        shape = x.shape
        assert len(shape) == 4, "expected a 4D input"
        N, C, H, W = shape
        out = torch.empty_like(x)
        total = N * C * H * W
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _roll_sin_kernel[grid](
            x, out, N, C, H, W,
            int(s1), int(s2),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
