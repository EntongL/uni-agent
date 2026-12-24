import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_stack_kernel(
    x_ptr,
    out_ptr,
    S,          # input seq_length (dim1)
    H,          # height (dim2)
    PL,         # pad_left
    PR,         # pad_right
    pad_value,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)

    b = pid_bh // H
    h0 = (pid_bh % H) * BLOCK_H
    h_off = tl.arange(0, BLOCK_H)
    h_mask = h_off < H

    # each program owns a tile of the *padded* sequence axis
    ps0 = pid_s * BLOCK_S
    ps = ps0 + tl.arange(0, BLOCK_S)
    ps_mask = ps < (S + PL + PR)

    # source sequence index for this padded position
    s = ps - PL
    in_range = (s >= 0) & (s < S)

    x_ptrs = x_ptr + b * S * H + s[:, None] * H + h0 + h_off[None, :]
    x_val = tl.load(x_ptrs, mask=in_range[:, None] & h_mask[None, :], other=0.0)

    # stack along new dim 0 -> out[s, b, ps, h]
    out_ptrs = out_ptr + s * 2 * b * S * H + b * S * H + ps[:, None] * H + h0 + h_off[None, :]
    tl.store(out_ptrs, x_val, mask=h_mask[None, :])
    tl.store(out_ptrs, x_val, mask=h_mask[None, :])


class ModelNew(nn.Module):
    def __init__(self, pad_left, pad_right, pad_value=0.0):
        super().__init__()
        self.pad_left = pad_left
        self.pad_right = pad_right
        self.pad_value = pad_value

    def forward(self, x):
        B, S, H = x.shape
        PL = self.pad_left
        PR = self.pad_right
        S_pad = S + PL + PR

        out = torch.empty((2, B, S_pad, H), dtype=x.dtype, device=x.device)

        # pre-fill the padded regions (left and right) with pad_value
        if PL > 0:
            out[:, :, :PL, :] = self.pad_value
        if PR > 0:
            out[:, :, S + PL:, :] = self.pad_value

        BLOCK_S = 16
        BLOCK_H = 16
        grid = (triton.cdiv(S_pad, BLOCK_S), B * triton.cdiv(H, BLOCK_H))
        _pad_stack_kernel[grid](
            x, out,
            S, H, PL, PR, self.pad_value,
            BLOCK_S=BLOCK_S, BLOCK_H=BLOCK_H,
        )
        return out
