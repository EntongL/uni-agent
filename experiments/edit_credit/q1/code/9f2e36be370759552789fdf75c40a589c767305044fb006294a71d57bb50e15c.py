import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(
    Xp, Op,
    H, W, C,
    shift_h, shift_w,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    # scalar (h, w) -> rolled source (sh, sw)
    sh = (pid_h - shift_h) % H
    sw = (pid_w - shift_w) % W

    offs_c = tl.arange(0, BLOCK_C)
    mask = offs_c < C

    base_out = (pid_n * H + pid_h) * W * C + pid_w * C
    base_in = (pid_n * H + sh) * W * C + sw * C

    vals = tl.sin(tl.load(Xp + base_in + offs_c, mask=mask))
    tl.store(Op + base_out + offs_c, vals, mask=mask)


def _roll_sin_triton(x, shift_amount):
    N, H, W, C = x.shape
    shift_h, shift_w = shift_amount
    out = torch.empty_like(x)

    BLOCK_C = triton.next_power_of_2(max(1, C))
    grid = (N, H, W)
    _roll_sin_kernel[grid](
        x, out,
        H, W, C,
        shift_h, shift_w,
        BLOCK_C=BLOCK_C,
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
