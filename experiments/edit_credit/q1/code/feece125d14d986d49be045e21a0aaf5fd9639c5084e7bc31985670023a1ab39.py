import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _silu_argmax_kernel(x_ptr, out_ptr, C, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    row = tl.program_id(0)
    c_offsets = tl.arange(0, BLOCK_C)
    hw_offsets = tl.arange(0, BLOCK_HW)
    # Load x[row, c, hw] for all c and hw
    # x shape: (batch, C, H, W), contiguous
    # x[row, c, hw] is at row*C*HW + c*HW + hw
    mask_c = c_offsets < C
    mask_hw = hw_offsets < HW
    mask = mask_c[:, None] & mask_hw[None, :]
    # Load with 0 for out-of-bounds; we'll mask after silu
    vals = tl.load(x_ptr + row * C * HW + c_offsets[:, None] * HW + hw_offsets[None, :],
                   mask=mask, other=0.0)
    # Apply silu: x * sigmoid(x) = x / (1 + exp(-x))
    silu_vals = vals / (1 + tl.exp(-vals))
    # Mask out-of-range channels to -inf so they never win argmax
    silu_vals = tl.where(mask_c[:, None], silu_vals, float('-inf'))
    # Argmax over channel dimension (axis 0)
    result = tl.argmax(silu_vals, axis=0)
    tl.store(out_ptr + row * HW + hw_offsets, result, mask=mask_hw)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.input_shape = input_shape

    def forward(self, x):
        batch_size, C, H, W = x.shape
        HW = H * W
        out = torch.empty((batch_size, H, W), device=x.device, dtype=torch.int64)

        BLOCK_C = triton.next_power_of_2(C)
        BLOCK_HW = triton.next_power_of_2(HW)

        _silu_argmax_kernel[(batch_size,)](
            x, out, C, HW,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=BLOCK_HW,
        )
        return out
