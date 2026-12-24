import torch
import triton
import triton.language as tl


@triton.jit
def _roll_sin_kernel(
    Xp, Op,
    N, H, W, C,
    shift_h, shift_w,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h0 = pid_h * BLOCK_H
    w0 = pid_w * BLOCK_W
    offs_h = h0 + tl.arange(0, BLOCK_H)
    offs_w = w0 + tl.arange(0, BLOCK_W)
    offs_c = tl.arange(0, BLOCK_C)

    # source indices after torch.roll(x, shifts=(shift_h, shift_w), dims=(1, 2))
    #   dim1 (H) shift +shift_h -> src_h = (offs_h - shift_h) mod H
    #   dim2 (W) shift +shift_w -> src_w = (offs_w - shift_w) mod W
    src_h = (offs_h - shift_h) % H
    src_w = (offs_w - shift_w) % W

    base_n = pid_n * H * W * C
    in_ptrs = Xp + base_n + (src_h[:, None] * W + src_w[None, :]) * C \
        + offs_c[None, None, :]
    in_vals = tl.load(in_ptrs)

    out_ptrs = Op + base_n + (offs_h[:, None] * W + offs_w[None, :]) * C \
        + offs_c[None, None, :]
    tl.store(out_ptrs, tl.sin(in_vals))


def _roll_sin_triton(x, shift_amount):
    N, H, W, C = x.shape
    shift_h, shift_w = shift_amount
    out = torch.empty_like(x)

    BLOCK_C = triton.next_power_of_2(max(1, C))
    BLOCK_H = 1
    BLOCK_W = 4

    grid = (N, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))
    _roll_sin_kernel[grid](
        x, out,
        N, H, W, C,
        shift_h, shift_w,
        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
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
