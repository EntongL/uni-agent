import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _hardswish_stack_kernel(
    x_ptr,
    out_ptr,
    total,
    in_dim,
    B,
    HW,
    BLOCK_SIZE: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
):
    # out shape: (in_dim, in_dim, B, H, W)  -> total = in_dim*in_dim*B*HW
    # x shape:   (B, H, W)                  -> x[b,h,w]
    # out[i, j, b, hw] = hardswish(x[b, hw])
    pid0 = tl.program_id(0)
    offs = pid0 * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < total

    # decode linear index into (i, j, b, hw)
    ijhw = tl.where(mask, offs, 0)
    i = ijhw // (in_dim * B * HW)
    rem = ijhw % (in_dim * B * HW)
    j = rem // (B * HW)
    rem = rem % (B * HW)
    b = rem // HW
    hw = rem % HW
    x_idx = b * HW + hw

    x = tl.load(x_ptr + x_idx, mask=mask)
    y = x * tl.minimum(tl.maximum(x + 3.0, 0.0), 6.0) / 6.0
    tl.store(out_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int, stack_axis: int, hardswish_shape: tuple):
        super().__init__()
        self.input_dim = input_dim
        self.stack_axis = stack_axis
        self.hardswish_shape = hardswish_shape
        self.hardswish = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = self.input_dim
        B = x.shape[0]
        HW = x.numel() // B
        out = torch.empty((in_dim, in_dim, B, x.shape[1], x.shape[2]),
                          device=x.device, dtype=x.dtype)
        total = out.numel()
        BLOCK_SIZE = 1024
        NUM_PROGRAMS = 256
        grid = (NUM_PROGRAMS,)
        _hardswish_stack_kernel[grid](
            x, out, total, in_dim, B, HW,
            BLOCK_SIZE=BLOCK_SIZE,
            NUM_PROGRAMS=NUM_PROGRAMS,
        )
        return out
