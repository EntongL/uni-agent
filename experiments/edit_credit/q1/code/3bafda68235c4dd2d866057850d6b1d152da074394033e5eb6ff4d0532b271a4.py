import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(
    Xp, Op,
    N, H, W, C,
    shift_h, shift_w,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * H * W * C

    mask = offs < total
    # decompose flat offset into (n, h, w, c) row-major over (N, H, W, C)
    c = offs % C
    hw = offs // C
    w = hw % W
    nh = hw // W
    h = nh % H
    n = nh // H

    # torch.roll(x, shifts=(shift_h, shift_w), dims=(1, 2)):
    #   out[n, h, w, c] = sin(x[n, (h - shift_h) mod H, (w - shift_w) mod W, c])
    sh = (h - shift_h) % H
    sw = (w - shift_w) % W
    src = (((n * H + sh) * W + sw) * C + c)

    vals = tl.sin(tl.load(Xp + src, mask=mask))
    tl.store(Op + offs, vals, mask=mask)


def _roll_sin_triton(x, shift_amount):
    N, H, W, C = x.shape
    shift_h, shift_w = shift_amount
    out = torch.empty_like(x)

    BLOCK = 1024
    total = N * H * W * C
    grid = (triton.cdiv(total, BLOCK),)
    _roll_sin_kernel[grid](
        x, out,
        N, H, W, C,
        shift_h, shift_w,
        BLOCK=BLOCK,
    )
    return out


class ModelNew(torch.nn.Module):
    def __init__(self, shift_amount):
        super().__init__()
        self.shift_amount = shift_amount

    def forward(self, x):
        return _roll_sin_triton(x, self.shift_amount)


shift_amount = (1, -1)


def get_inputs():
    return [torch.randn(16, 3, 256, 256)]


def get_init_inputs():
    return [shift_amount]
