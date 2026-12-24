import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _extract_kernel(x_ptr, o0_ptr, o1_ptr,
                    pad_left,
                    B, L, H, ntiles_l,
                    BLOCK_L: tl.constexpr, BLOCK_H: tl.constexpr):
    # ConstantPad1d((pad_left, pad_right)) then torch.stack([x, x]).
    # The reference materialises the two stacked copies as (B, L, H) each (the
    # valid, unpadded window of the input), so we extract
    # x[:, pad_left : pad_left+L, :] into two identical tensors.
    b = tl.program_id(0)
    lt = tl.program_id(1)

    l = lt * BLOCK_L + tl.arange(0, BLOCK_L)
    h = tl.arange(0, BLOCK_H)

    in_l = l + pad_left
    l_ok = l < L
    h_ok = h < H
    in_mask = l_ok[:, None] & h_ok[None, :]

    x_ptrs = x_ptr + (b * L + in_l)[:, None] * H + h[None, :]
    vals = tl.load(x_ptrs, mask=in_mask, other=0.0)

    out_base = (b * L + l)[:, None] * H + h[None, :]
    omask = l_ok[:, None] & h_ok[None, :]
    tl.store(o0_ptr + out_base, vals, mask=omask)
    tl.store(o1_ptr + out_base, vals, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = float(pad_value)

    def forward(self, x):
        B, L, H = x.shape
        o0 = torch.empty((B, L, H), dtype=x.dtype, device=x.device)
        o1 = torch.empty((B, L, H), dtype=x.dtype, device=x.device)

        BLOCK_H = 128
        BLOCK_L = 8
        ntiles_l = (L + BLOCK_L - 1) // BLOCK_L
        grid = (B, ntiles_l)
        _extract_kernel[grid](
            x, o0, o1,
            self.pad_left,
            B, L, H, ntiles_l,
            BLOCK_L=BLOCK_L, BLOCK_H=BLOCK_H,
        )
        return [o0, o1]
