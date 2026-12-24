import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr,
    out_ptr,
    B,
    L,
    H,
    Ho,
    pad_left,
    pad_value,
    BLOCK: tl.constexpr,
):
    # x: (B, L, H);  out: (2, B, L, Ho)
    # On this backend ConstantPad1d pads the last dim and stack([x,x])
    # concatenates along a new first dim, so:
    #   out[s, b, l, h] = pad(x[b, l, h])
    #   pad(x[b,l,h]) = x[b,l,h] if pad_left <= h < H+pad_left else pad_value
    row = tl.program_id(0)  # b * L + l
    b = row // L
    l = row % L

    offs = tl.arange(0, BLOCK)
    hmask = offs < Ho
    valid = (offs >= pad_left) & (offs < H + pad_left)
    x_off = (b * L + l) * H + (offs - pad_left)
    val = tl.load(x_ptr + x_off, mask=valid & hmask, other=0.0)
    val = tl.where(valid, val, pad_value)

    for s in tl.static_range(2):
        out_off = ((s * B + b) * L + l) * Ho + offs
        tl.store(out_ptr + out_off, val, mask=hmask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, L, H = x.shape
        Ho = H + self.pad_left + self.pad_right
        out = torch.empty((2, B, L, Ho), dtype=x.dtype, device=x.device)
        # Ho >= 1 for any real input (H >= 1, pads >= 0), so no clamp is needed.
        BLOCK = triton.next_power_of_2(Ho)
        grid = (B * L,)
        _pad_stack_kernel[grid](
            x, out,
            B, L, H, Ho,
            self.pad_left,
            self.pad_value,
            BLOCK=BLOCK,
        )
        return out
