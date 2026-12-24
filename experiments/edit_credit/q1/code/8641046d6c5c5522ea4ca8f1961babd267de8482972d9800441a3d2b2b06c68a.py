import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(x_ptr, out_ptr,
                      pad_left, pad_right, pad_value,
                      B, L, H, out_L,
                      BLOCK_L: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    # pid -> (i, b, l_tile)
    lt = pid % ((L + BLOCK_L - 1) // BLOCK_L)
    rem = pid // ((L + BLOCK_L - 1) // BLOCK_L)
    b = rem % B
    i = rem // B

    l = lt * BLOCK_L + tl.arange(0, BLOCK_L)
    h = tl.arange(0, BLOCK_H)

    in_l = l - pad_left
    l_ok = (l < out_L) & (in_l >= 0) & (in_l < L)
    h_ok = h < H
    in_mask = l_ok[:, None] & h_ok[None, :]

    x_ptrs = x_ptr + (b * L + in_l)[:, None] * H + h[None, :]
    vals = tl.load(x_ptrs, mask=in_mask, other=pad_value)

    out_base = ((i * B + b) * out_L + l)[:, None] * H + h[None, :]
    omask = (l < out_L)[:, None] & (h < H)[None, :]
    tl.store(out_ptr + out_base, vals, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = float(pad_value)

    def forward(self, x):
        B, L, H = x.shape
        out_L = L + self.pad_left + self.pad_right
        out = torch.empty((2, B, out_L, H), dtype=x.dtype, device=x.device)

        BLOCK_H = max(16, triton.next_power_of_2(H))
        BLOCK_L = 8
        ntiles_l = (L + BLOCK_L - 1) // BLOCK_L
        grid = (2 * B * ntiles_l,)
        _pad_stack_kernel[grid](
            x, out,
            self.pad_left, self.pad_right, self.pad_value,
            B, L, H, out_L,
            BLOCK_L=BLOCK_L, BLOCK_H=BLOCK_H,
        )
        return out
