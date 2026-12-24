import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    X, Out,
    B, S, H, Hout,
    pad_left, pad_value,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program handles one (b, s) row of Hout output columns, for both
    # stacked copies (new dim index 0 and 1).
    nb = B * S
    s = pid % S
    b = (pid // S) % B

    cols = tl.arange(0, BLOCK)
    mask = cols < Hout

    # Gather source values: out_col maps to in_col = out_col - pad_left.
    in_col = cols - pad_left
    valid = (in_col >= 0) & (in_col < H)
    x_ptr = X + ((b * S + s) * H) + in_col
    vals = tl.load(x_ptr, mask=valid & mask, other=0.0)
    out_vals = tl.where(valid & mask, vals, pad_value)

    base = ((0 * B + b) * S + s) * Hout
    tl.store(Out + base + cols, out_vals, mask=mask)
    base1 = ((1 * B + b) * S + s) * Hout
    tl.store(Out + base1 + cols, out_vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, S, H = x.shape
        Hout = H + self.pad_left + self.pad_right
        out = torch.empty((2, B, S, Hout), device=x.device, dtype=x.dtype)
        grid = (B * S,)
        _pad_stack_kernel[grid](
            x, out,
            B, S, H, Hout,
            self.pad_left, self.pad_value,
            BLOCK=triton.next_power_of_2(Hout),
        )
        return out
